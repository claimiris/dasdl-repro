"""
dldas_seismic.py -- guided unsupervised DLDAS (Saad, Ravasi & Alkhalifah, 2024, arXiv:2405.07660) applied to
seismic SEG-Y data: synthetic Marmousi2, 2D land (Poland vibroseis), 2D marine (USGS), 3D marine (F3 Netherlands).

The network, loss (LogCosh), optimiser (Adam), LR schedule, early stopping (patience 5 on training loss), 48x48
patches with shift 8, band-pass -> median filter -> |CWT| (Mexican hat, 19th scale) guide, and the f-k dip
filter are the upstream ones (dasdl-repro).  What this module adds:

  * a dependency-free SEG-Y reader (memory-mapped; IBM/IEEE/int formats; big/little endian) + header inspection
  * data acquisition that works on Colab (Drive) and Kaggle (/kaggle/input), extracting only the needed archive
    members (nested archives supported)
  * dataset-specific selection of manageable 2D sections (shot gathers, trace windows, 3D inlines/crosslines)
  * dataset-specific preprocessing parameters: decimation, time window, band (auto from the spectrum), and an
    optional *invertible* gain (AGC or t^p) for pre-stack data; the gain is removed again after denoising
  * training with a checkpoint after EVERY epoch (weights) + full resume state (weights + Adam state + early-stop
    counter + history), so a Colab/Kaggle disconnect resumes at the last finished epoch
  * synthetic noise injection with a verified clean reference (SNR in dB), unsupervised evaluation for field data
    (local-similarity signal leakage, Chen & Fomel 2015), and cross-application of a trained model to unseen sections

Seismic-specific note: the paper's last step d - fkdip(d, 0.02) removes a narrow cone around wavenumber k = 0.
In DAS that is horizontal optical noise, but flat reflectors in stacked / migrated sections also live at k ~ 0.
Both outputs are therefore always kept: `dl` (network only) and `den` (network + f-k dip, the paper's output).
"""
import fnmatch
import json
import os
import shutil
import tarfile
import time
import zipfile

import numpy as np

FORGE_P99 = 94.0     # 99th-percentile |BP| of FORGE EQ68: the amplitude scale the upstream LogCosh settings were tuned on


# ============================================================================================ platform / paths
def platform():
    if os.path.isdir('/kaggle/input') or 'KAGGLE_KERNEL_RUN_TYPE' in os.environ:
        return 'kaggle'
    try:
        import google.colab  # noqa: F401
        return 'colab'
    except ImportError:
        return 'local'


def default_root(name):
    p = platform()
    if p == 'colab':
        return f'/content/drive/MyDrive/dldas_seismic/{name}'      # survives a runtime disconnect
    if p == 'kaggle':
        return f'/kaggle/working/dldas_seismic/{name}'             # becomes the notebook output on "Save Version"
    return os.path.abspath(f'./dldas_seismic/{name}')


def default_scratch():
    return '/content/scratch' if platform() == 'colab' else '/tmp/dldas_scratch'


def default_search_roots():
    p = platform()
    if p == 'colab':
        return ['/content/drive/MyDrive', '/content/upload']
    if p == 'kaggle':
        return ['/kaggle/input']
    return [os.path.abspath('.')]


def workspace(name, root=None):
    root = root or default_root(name)
    d = {k: os.path.join(root, k) for k in ('cache', 'models', 'results', 'logs')}
    d['root'] = root
    d['scratch'] = os.path.join(default_scratch(), name)
    for v in d.values():
        os.makedirs(v, exist_ok=True)
    if platform() == 'kaggle':
        kaggle_restore(name, root)
    print(f'platform={platform()}  root={root}')
    return d


def kaggle_restore(name, root):
    """Kaggle: /kaggle/working is empty in a new session.  If the output of an earlier run of this notebook was
    attached as an input (Add Input -> Your Work -> this notebook), copy its dldas_seismic/<name> folder back so
    training resumes from the last saved epoch."""
    if os.path.exists(os.path.join(root, 'models')) and os.listdir(os.path.join(root, 'models')):
        return
    for dp, dns, _ in os.walk('/kaggle/input'):
        if os.path.basename(dp) == name and os.path.basename(os.path.dirname(dp)) == 'dldas_seismic':
            print('restoring previous Kaggle output from', dp)
            shutil.copytree(dp, root, dirs_exist_ok=True)
            return


def save_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, default=_jsonable)
    os.replace(tmp, path)


def load_json(path, default=None):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ============================================================================================ data acquisition
ARCHIVE_EXT = ('.tar.gz', '.tgz', '.tar.bz2', '.tbz2', '.tar.xz', '.tar', '.zip')
SEGY_EXT = ('.sgy', '.segy', '.seg')


def is_archive(p):
    return p.lower().endswith(ARCHIVE_EXT)


def is_segy(p):
    return p.lower().endswith(SEGY_EXT)


def is_gz_segy(p):
    """A single gzipped SEG-Y (e.g. the BP 2004 benchmark parts, shots0001_0200.segy.gz), not a .tar.gz."""
    return p.lower().endswith(tuple(e + '.gz' for e in SEGY_EXT))


def gunzip_file(src, dest_dir):
    """Stream-decompress a .segy.gz into dest_dir (written as .part, then renamed).  A finished output is reused:
    its size is checked against the gzip trailer (ISIZE = uncompressed size mod 2**32)."""
    import gzip
    import struct
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, os.path.basename(src)[:-3])
    with open(src, 'rb') as f:
        f.seek(-4, os.SEEK_END)
        isize = struct.unpack('<I', f.read(4))[0]
    if os.path.exists(out) and os.path.getsize(out) % (1 << 32) == isize:
        print('already decompressed:', out)
        return out
    print(f'decompressing {os.path.basename(src)} ({os.path.getsize(src) / 1e9:.2f} GB) -> {dest_dir}', flush=True)
    t0 = time.time()
    with gzip.open(src, 'rb') as fi, open(out + '.part', 'wb') as fo:
        shutil.copyfileobj(fi, fo, 1 << 24)
    os.replace(out + '.part', out)
    print(f'  {os.path.getsize(out) / 1e9:.2f} GB in {time.time() - t0:.0f} s')
    return out


def find_file(names, roots, max_depth=7):
    """First hit for names[0] in any root, else names[1], ... (case-insensitive, follows Drive shortcuts)."""
    want = [n.lower() for n in names]
    hits = {}
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        base = root.rstrip('/').count('/')
        for dp, dns, fns in os.walk(root, followlinks=True):
            if dp.count('/') - base >= max_depth:
                dns[:] = []
            dns[:] = [d for d in dns if not d.startswith('.') and d != 'dldas_seismic']
            for fn in fns:
                lf = fn.lower()
                if lf in want and lf not in hits:
                    hits[lf] = os.path.join(dp, fn)
            if want[0] in hits:
                return hits[want[0]]
    for n in want:
        if n in hits:
            return hits[n]
    return None


def download(url, dest_dir):
    """'gdrive:<file id>' (needs the file shared as 'anyone with the link') or a plain http(s) URL."""
    os.makedirs(dest_dir, exist_ok=True)
    if url.startswith('gdrive:'):
        import subprocess, sys
        try:
            import gdown  # noqa: F401
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'], check=True)
        import gdown
        out = gdown.download(id=url.split(':', 1)[1], output=dest_dir + '/', quiet=False)
        return out
    import requests
    out = os.path.join(dest_dir, url.split('?')[0].rstrip('/').split('/')[-1])
    if os.path.exists(out):
        return out
    part = out + '.part'
    done = os.path.getsize(part) if os.path.exists(part) else 0      # resume an interrupted download
    hdr = {'Range': f'bytes={done}-'} if done else {}
    with requests.get(url, stream=True, timeout=60, headers=hdr) as r:
        r.raise_for_status()
        if done and r.status_code != 206:
            done = 0                                                  # server ignored Range: start again
        total = done + int(r.headers.get('Content-Length', 0))
        t0, last = time.time(), 0.0
        with open(part, 'ab' if done else 'wb') as f:
            for c in r.iter_content(1 << 22):
                f.write(c)
                done += len(c)
                if time.time() - last > 30:
                    last = time.time()
                    print(f'  {done / 1e9:.2f} / {total / 1e9:.2f} GB  ({done / 1e6 / max(1e-3, last - t0):.0f} MB/s)', flush=True)
    if total and os.path.getsize(part) != total:
        raise IOError(f'{out}: got {os.path.getsize(part)} of {total} bytes; run again to resume')
    os.replace(part, out)
    return out


def _match(name, patterns):
    b = os.path.basename(name).lower()
    return any(fnmatch.fnmatch(b, p.lower()) or fnmatch.fnmatch(name.lower(), p.lower()) for p in patterns)


def extract_members(archive, patterns, dest, stop_after_first=False):
    """Extract only members whose name matches `patterns` (fnmatch).  tar archives are streamed, so a multi-GB
    .tar.gz is read once and nothing else is written to disk."""
    os.makedirs(dest, exist_ok=True)
    out = []
    print(f'scanning {os.path.basename(archive)} ({os.path.getsize(archive) / 1e9:.2f} GB) for {patterns}', flush=True)
    t0 = time.time()
    if archive.lower().endswith('.zip'):
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():
                if m.is_dir() or not _match(m.filename, patterns):
                    continue
                p = os.path.join(dest, os.path.basename(m.filename))
                if not (os.path.exists(p) and os.path.getsize(p) == m.file_size):
                    with z.open(m) as src, open(p + '.part', 'wb') as dst:
                        shutil.copyfileobj(src, dst, 1 << 22)
                    os.replace(p + '.part', p)
                out.append(p); print('  ->', p, f'{m.file_size / 1e6:.1f} MB', flush=True)
                if stop_after_first:
                    break
    else:
        with tarfile.open(archive, 'r|*') as t:
            for m in t:
                if not m.isfile() or not _match(m.name, patterns):
                    continue
                p = os.path.join(dest, os.path.basename(m.name))
                if not (os.path.exists(p) and os.path.getsize(p) == m.size):
                    src = t.extractfile(m)
                    with open(p + '.part', 'wb') as dst:
                        shutil.copyfileobj(src, dst, 1 << 22)
                    os.replace(p + '.part', p)
                out.append(p); print('  ->', p, f'{m.size / 1e6:.1f} MB', flush=True)
                if stop_after_first:
                    break
    print(f'  {len(out)} file(s) in {time.time() - t0:.0f} s')
    return out


GENERIC_SEGY = ['*.sgy', '*.segy', '*.seg']


def obtain_segy(cfg, dirs, roots=None):
    """Return the path of the SEG-Y to use, unwrapping (nested) archives as needed."""
    roots = list(roots or default_search_roots()) + [dirs['scratch']]
    path = find_file(cfg['candidates'], roots)
    if path is None and cfg.get('downloads'):
        for url in cfg['downloads']:
            print('downloading', url)
            path = download(url, dirs['scratch'])
            if path:
                break
    if path is None:
        raise FileNotFoundError(
            f"none of {cfg['candidates']} found under {roots}.\n"
            "Colab: put the file somewhere in MyDrive (or add a shortcut to the shared folder in MyDrive).\n"
            "Kaggle: Add Input -> upload the file as a Dataset (or attach the public dataset).\n"
            "Or set CFG['downloads'] = ['gdrive:<file id>'] / ['https://...'].")
    print('found', path)
    if is_gz_segy(path):
        path = gunzip_file(path, dirs['scratch'])
    levels = cfg.get('member_patterns', [])
    depth = 0
    extracted_all = []
    while is_archive(path):
        pats = levels[depth] if depth < len(levels) else GENERIC_SEGY
        out = extract_members(path, pats, dirs['scratch'], stop_after_first=cfg.get('stop_after_first', False)
                              and depth == 0)
        extracted_all += out
        segys = [p for p in out if is_segy(p)]
        archs = [p for p in out if is_archive(p)]
        if segys:
            path = pick_segy(segys, cfg.get('prefer'))
        elif archs:
            path = archs[0]
        else:
            raise FileNotFoundError(f'no SEG-Y / archive matching {pats} inside {path}')
        depth += 1
    others = [p for p in extracted_all if not is_segy(p) and not is_archive(p)]
    if others:
        print('\nmetadata files extracted with the data:')
        for p in others:
            print('  ', p)
    return path, others


def pick_segy(paths, prefer=None):
    if prefer:
        pref = [p for p in paths if prefer.lower() in os.path.basename(p).lower()]
        if pref:
            return max(pref, key=os.path.getsize)
    return max(paths, key=os.path.getsize)


def show_text_files(paths, n_lines=25, max_files=8):
    for p in paths[:max_files]:
        if os.path.getsize(p) > 5e6 or p.lower().endswith(('.pdf', '.doc', '.docx', '.xls', '.xlsx')):
            print(f'--- {os.path.basename(p)} ({os.path.getsize(p) / 1e6:.2f} MB, not printed)')
            continue
        print(f'--- {os.path.basename(p)}')
        with open(p, 'rb') as f:
            txt = f.read(20000).decode('latin-1', errors='replace').splitlines()
        print('\n'.join(txt[:n_lines]))


# ============================================================================================ SEG-Y reader
HEADER_FIELDS = {   # name: (byte offset 0-based, n bytes)  -- SEG-Y rev 1 standard trace header
    'TRACE_SEQUENCE_LINE': (0, 4), 'TRACE_SEQUENCE_FILE': (4, 4), 'FieldRecord': (8, 4), 'TraceNumber': (12, 4),
    'EnergySourcePoint': (16, 4), 'CDP': (20, 4), 'CDP_TRACE': (24, 4), 'TraceIdentificationCode': (28, 2),
    'offset': (36, 4), 'ReceiverGroupElevation': (40, 4), 'SourceSurfaceElevation': (44, 4),
    'ElevationScalar': (68, 2), 'SourceGroupScalar': (70, 2), 'SourceX': (72, 4), 'SourceY': (76, 4),
    'GroupX': (80, 4), 'GroupY': (84, 4), 'CoordinateUnits': (88, 2), 'DelayRecordingTime': (108, 2),
    'TRACE_SAMPLE_COUNT': (114, 2), 'TRACE_SAMPLE_INTERVAL': (116, 2), 'CDP_X': (180, 4), 'CDP_Y': (184, 4),
    'INLINE_3D': (188, 4), 'CROSSLINE_3D': (192, 4), 'ShotPoint': (196, 4),
}
BYTES_PER_SAMPLE = {1: 4, 2: 4, 3: 2, 5: 4, 6: 8, 8: 1, 11: 2, 16: 1}
FORMAT_NAME = {1: 'IBM float32', 2: 'int32', 3: 'int16', 5: 'IEEE float32', 6: 'IEEE float64', 8: 'int8',
               11: 'uint16', 16: 'uint8'}
IL_XL_CANDIDATES = [(188, 192), (8, 20), (220, 224), (16, 20)]


def ibm2ieee(u):
    u = u.astype(np.uint32, copy=False)
    sign = np.where(u >> 31, -1.0, 1.0)
    expo = ((u >> 24) & 0x7F).astype(np.int32) - 64
    mant = (u & 0x00FFFFFF).astype(np.float64) / 16777216.0
    return sign * mant * np.power(16.0, expo)


def _decode_text(b):
    ebc = b.decode('cp037', errors='replace')
    asc = b.decode('latin-1', errors='replace')
    score = lambda s: sum(c.isalnum() or c == ' ' for c in s)
    s = ebc if score(ebc) > score(asc) else asc
    return '\n'.join(s[i:i + 80].rstrip() for i in range(0, len(s), 80))


class SegyFile:
    """Memory-mapped SEG-Y with fixed trace length.  Traces are returned as float64 (ntr, ns)."""

    def __init__(self, path, dt_override=None, verbose=True, header_cache=None):
        self.path = path
        self.header_cache = header_cache
        size = os.path.getsize(path)
        with open(path, 'rb') as f:
            head = f.read(3600)
        self.text = _decode_text(head[:3200])
        bh = head[3200:3600]
        for e in ('>', '<'):
            fmt = int(np.frombuffer(bh[24:26], e + 'i2')[0])
            if fmt in BYTES_PER_SAMPLE:
                break
        else:
            raise ValueError(f'{path}: unknown sample format code in binary header')
        self.endian, self.fmt, self.bps = e, fmt, BYTES_PER_SAMPLE[fmt]
        u2 = lambda buf, o: int(np.frombuffer(buf[o:o + 2], e + 'u2')[0])
        i2 = lambda buf, o: int(np.frombuffer(buf[o:o + 2], e + 'i2')[0])
        n_ext = i2(bh, 304)
        self.n_ext = n_ext
        start = 3600 + max(n_ext, 0) * 3200
        with open(path, 'rb') as f:
            f.seek(start)
            th = f.read(240)
        ns_bin, ns_tr = u2(bh, 20), u2(th, 114)
        dt_bin, dt_tr = u2(bh, 16), u2(th, 116)
        ns = None
        for cand in (ns_bin, ns_tr):
            if cand > 0 and (size - start) % (240 + cand * self.bps) == 0:
                ns = cand
                break
        if ns is None:
            ns = ns_bin or ns_tr
            print(f'!! file size is not a whole number of traces for ns={ns}: trailing bytes ignored')
        self.ns = ns
        self.trace_bytes = 240 + ns * self.bps
        self.ntr = (size - start) // self.trace_bytes
        dt_us = dt_bin or dt_tr
        self.dt = dt_override or (dt_us / 1e6 if dt_us else None)
        self.data_start = start
        self.mm = np.memmap(path, np.uint8, 'r', offset=start, shape=(self.ntr, self.trace_bytes))
        self._H = None
        if verbose:
            print(f'{os.path.basename(path)}: {size / 1e9:.3f} GB, {self.ntr} traces x {ns} samples, '
                  f'dt = {self.dt * 1e3 if self.dt else None} ms, format {fmt} ({FORMAT_NAME.get(fmt)}), '
                  f'{"big" if e == ">" else "little"}-endian, {max(n_ext, 0)} extended textual header(s)')
            if not self.dt:
                print('!! no sample interval in the headers: set CFG["dt_override"] (seconds)')

    # -------------------------------------------------------------------------------- headers
    def headers(self, cache=None):
        """All 240-byte trace headers (ntr, 240) uint8, cached to an .npy file if `cache` is given."""
        cache = cache or self.header_cache
        if self._H is None:
            if cache and os.path.exists(cache) and np.load(cache, mmap_mode='r').shape == (self.ntr, 240):
                self._H = np.load(cache)
            else:
                t0 = time.time()
                self._H = np.empty((self.ntr, 240), np.uint8)
                for i in range(0, self.ntr, 50000):
                    self._H[i:i + 50000] = self.mm[i:i + 50000, :240]
                print(f'read {self.ntr} trace headers in {time.time() - t0:.0f} s')
                if cache:
                    np.save(cache, self._H)
        return self._H

    def field(self, name_or_pos):
        o, n = HEADER_FIELDS[name_or_pos] if isinstance(name_or_pos, str) else name_or_pos
        H = self.headers()
        return np.ascontiguousarray(H[:, o:o + n]).view(self.endian + ('i4' if n == 4 else 'i2')).ravel().astype(np.int64)

    def coord(self, name):
        v = self.field(name).astype(float)
        s = self.field('SourceGroupScalar')
        s = np.where(s == 0, 1, s).astype(float)
        return np.where(s < 0, v / np.abs(s), v * s)

    # -------------------------------------------------------------------------------- samples
    def traces(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        raw = np.ascontiguousarray(self.mm[idx, 240:])
        e = self.endian
        if self.fmt == 1:
            a = ibm2ieee(raw.view(e + 'u4'))
        else:
            dt = {2: 'i4', 3: 'i2', 5: 'f4', 6: 'f8', 8: 'i1', 11: 'u2', 16: 'u1'}[self.fmt]
            a = raw.view(e + dt if dt not in ('i1', 'u1') else dt).astype(np.float64)
        a = a.reshape(len(idx), self.ns)
        a[~np.isfinite(a)] = 0.0
        return a

    # -------------------------------------------------------------------------------- inspection
    def summary(self, fields=('FieldRecord', 'TraceNumber', 'CDP', 'offset', 'TraceIdentificationCode', 'SourceX',
                              'GroupX', 'CDP_X', 'CDP_Y', 'INLINE_3D', 'CROSSLINE_3D', 'ShotPoint',
                              'SourceGroupScalar', 'TRACE_SAMPLE_COUNT', 'TRACE_SAMPLE_INTERVAL')):
        s = dict(path=self.path, size_GB=os.path.getsize(self.path) / 1e9, n_traces=self.ntr, n_samples=self.ns,
                 dt_s=self.dt, record_length_s=(self.ns - 1) * self.dt if self.dt else None, format=self.fmt,
                 format_name=FORMAT_NAME.get(self.fmt), endian='big' if self.endian == '>' else 'little',
                 extended_text_headers=max(self.n_ext, 0), fields={})
        for f in fields:
            v = self.field(f)
            s['fields'][f] = dict(min=int(v.min()), max=int(v.max()), n_unique=int(len(np.unique(v))))
        return s

    def print_header_table(self, n=6, fields=('FieldRecord', 'TraceNumber', 'CDP', 'offset', 'INLINE_3D',
                                              'CROSSLINE_3D', 'SourceX', 'GroupX', 'CDP_X', 'CDP_Y')):
        vals = {f: self.field(f) for f in fields}
        print('trace ' + ' '.join(f'{f[:12]:>12s}' for f in fields))
        for i in list(range(min(n, self.ntr))) + [self.ntr - 1]:
            print(f'{i:5d} ' + ' '.join(f'{int(vals[f][i]):12d}' for f in fields))


def detect_il_xl(seg, pairs=None):
    """Find the inline/crossline byte pair of a post-stack 3D cube (189/193 first, then common alternatives).
    A pair is accepted only if it forms a regular grid: unique (il, xl) per trace, >4 values on both axes,
    and the crossline values are shared by the inlines (a shot/CDP numbering does not satisfy this).
    Alternative pairs are rejected for pre-stack data (varying offsets)."""
    ntr = seg.ntr
    n_off = len(np.unique(seg.field('offset')))
    for o1, o2 in (pairs or IL_XL_CANDIDATES):
        if (o1, o2) != (188, 192) and n_off > 2:
            continue
        il, xl = seg.field((o1, 4)), seg.field((o2, 4))
        ui, ux = np.unique(il), np.unique(xl)
        if len(ui) <= 4 or len(ux) <= 4:
            continue
        if len(np.unique(il * (xl.max() - xl.min() + 1) + (xl - xl.min()))) < 0.99 * ntr:
            continue
        if not (0.5 * ntr <= len(ui) * len(ux) <= 2.0 * ntr):
            continue
        # crossline sets of individual inlines must overlap (regular grid)
        sample = ui[np.linspace(0, len(ui) - 1, min(len(ui), 9)).astype(int)]
        sets = [set(xl[il == v].tolist()) for v in sample]
        ref = sets[len(sets) // 2]
        jac = np.median([len(ref & s_) / max(1, len(ref | s_)) for s_ in sets])
        if jac < 0.5:
            continue
        return (o1, o2), il, xl
    return None, None, None


def classify_geometry(seg, min_traces_per_shot=24):
    """'3d' (post-stack cube), 'shot' (2D pre-stack shot gathers) or 'traces' (2D stack / single-channel line)."""
    pair, _, _ = detect_il_xl(seg, [(188, 192)])
    if pair is not None:
        return '3d'
    ffid = seg.field('FieldRecord')
    u, c = np.unique(ffid, return_counts=True)
    if len(u) > 1 and np.median(c) >= min_traces_per_shot and len(np.unique(seg.field('offset'))) > 10:
        return 'shot'
    pair, _, _ = detect_il_xl(seg)
    return '3d' if pair is not None else 'traces'


# ============================================================================================ section selection
def _quantile_pick(values, q):
    values = np.asarray(sorted(values))
    return values[int(round(q * (len(values) - 1)))]


def plan_sections(seg, cfg):
    """List of section specs: dict(kind, key, label).  cfg['sections'] = 'auto' or an explicit list of
    ('shot', ffid) / ('traces', start) / ('inline', value|'mid'|quantile) / ('xline', ...)."""
    geom = cfg.get('geometry', 'auto')
    if geom == 'auto':
        geom = classify_geometry(seg)
    print('geometry:', geom)
    specs = cfg.get('sections', 'auto')
    qs = [0.5, 0.25, 0.75, 0.1, 0.9][:cfg.get('n_sections', 1)]
    out = []
    if specs == 'auto':
        if geom == 'shot':
            specs = [('shot', q) for q in qs]
        elif geom == '3d':
            specs = [('inline', 0.5), ('xline', 0.5), ('inline', 0.25), ('xline', 0.25)][:cfg.get('n_sections', 1)]
        else:
            specs = [('traces', q) for q in qs]
    for kind, key in specs:
        if kind == 'shot':
            ffid = seg.field('FieldRecord')
            u, c = np.unique(ffid, return_counts=True)
            full = u[c == np.bincount(c).argmax()]       # shots with the modal (complete) number of channels
            v = int(_quantile_pick(full, key)) if isinstance(key, float) else int(key)
            out.append(dict(kind='shot', key=v, label=f'shot{v}', geometry=geom))
        elif kind == 'traces':
            n = min(cfg.get('nx_max', 960), seg.ntr)
            s = int(round(key * (seg.ntr - n))) if isinstance(key, float) else int(key)
            s = int(np.clip(s, 0, seg.ntr - n))
            out.append(dict(kind='traces', key=s, label=f'tr{s}-{s + n - 1}', geometry=geom))
        elif kind in ('inline', 'xline'):
            pair, il, xl = detect_il_xl(seg)
            if pair is None:
                raise ValueError('no inline/crossline headers found; set CFG["il_xl_bytes"]')
            vals = np.unique(il if kind == 'inline' else xl)
            q = 0.5 if key == 'mid' else key
            v = int(_quantile_pick(vals, q)) if isinstance(q, float) else int(q)
            out.append(dict(kind=kind, key=v, label=f'{kind}{v}', geometry=geom, il_xl_bytes=list(pair)))
        else:
            raise ValueError(kind)
    return out


def section_trace_index(seg, spec, cfg):
    kind, key = spec['kind'], spec['key']
    if kind == 'shot':
        idx = np.where(seg.field('FieldRecord') == key)[0]
        tid = seg.field('TraceIdentificationCode')[idx]
        idx = idx[(tid == 0) | (tid == 1) | (tid == 2)]   # drop auxiliary traces (sweep, time break, uphole ...)
    elif kind == 'traces':
        n = min(cfg.get('nx_max', 960), seg.ntr)
        idx = np.arange(key, key + n)
    else:
        o1, o2 = spec['il_xl_bytes']
        il, xl = seg.field((o1, 4)), seg.field((o2, 4))
        if kind == 'inline':
            idx = np.where(il == key)[0]; idx = idx[np.argsort(xl[idx], kind='stable')]
        else:
            idx = np.where(xl == key)[0]; idx = idx[np.argsort(il[idx], kind='stable')]
    nx_max = cfg.get('nx_max', 960)
    if len(idx) > nx_max:                       # keep the central nx_max traces
        s = (len(idx) - nx_max) // 2
        idx = idx[s:s + nx_max]
    return idx


def trace_spacing(seg, idx, kind):
    try:
        if kind == 'shot':
            x, y = seg.coord('GroupX')[idx], seg.coord('GroupY')[idx]
        else:
            x, y = seg.coord('CDP_X')[idx], seg.coord('CDP_Y')[idx]
            if not np.any(x):
                x, y = seg.coord('GroupX')[idx], seg.coord('GroupY')[idx]
        d = np.hypot(np.diff(x), np.diff(y))
        d = d[d > 0]
        return float(np.median(d)) if len(d) else None
    except Exception:
        return None


def decimate_time(a, q):
    """Anti-alias (zero-phase IIR) decimation along axis 0 by integer q, in stages <= 10."""
    from scipy.signal import decimate
    while q > 1:
        f = next(f for f in range(min(q, 10), 1, -1) if q % f == 0)
        a = decimate(a, f, axis=0, zero_phase=True)
        q //= f
    return a


def auto_time_window(x, dt, nt_max, thr=0.02, margin_s=0.1):
    nt = x.shape[0]
    if nt <= nt_max:
        return 0
    from scipy.ndimage import uniform_filter1d
    env = uniform_filter1d(np.sqrt(np.mean(x ** 2, axis=1)), max(1, int(0.1 / dt)))
    above = np.where(env > thr * env.max())[0]
    s = max(0, (above[0] if len(above) else 0) - int(margin_s / dt))
    return int(min(s, nt - nt_max))


def read_section(seg, spec, cfg):
    idx = section_trace_index(seg, spec, cfg)
    a = seg.traces(idx).T                     # (ns, nx), time down the rows like the DAS (nt, nch) layout
    a -= a.mean(axis=0, keepdims=True)
    dt = seg.dt
    q = 1
    if cfg.get('dt_target') and dt < 0.99 * cfg['dt_target']:
        q = int(round(cfg['dt_target'] / dt))
        a = decimate_time(a, q)
        dt = dt * q
    nt_max = cfg.get('nt_max', 2000)
    t0 = cfg.get('t0', 'auto')
    s = auto_time_window(a, dt, nt_max) if t0 == 'auto' else int(round(float(t0) / dt))
    a = a[s:s + nt_max]
    meta = dict(spec, n_traces=len(idx), first_trace=int(idx[0]), last_trace=int(idx[-1]), decim=q, dt=dt,
                t_start_s=s * dt, nt=a.shape[0], nx=a.shape[1], dx_m=trace_spacing(seg, idx, spec['kind']))
    return a, meta


def load_or_read_sections(seg_getter, cfg, dirs):
    """Sections are cached (float32 .npz) in the persistent cache, so later runs never need the SEG-Y again."""
    plan_f = os.path.join(dirs['cache'], 'sections.json')
    plan = load_json(plan_f)
    secs = []
    if plan and all(os.path.exists(os.path.join(dirs['cache'], f"sec_{m['label']}.npz")) for m in plan):
        for m in plan:
            z = np.load(os.path.join(dirs['cache'], f"sec_{m['label']}.npz"))
            secs.append((z['data'].astype(np.float64), m))
        print('sections loaded from cache:', [m['label'] for m in plan])
        return secs
    seg = seg_getter()
    plan = []
    for spec in plan_sections(seg, cfg):
        a, m = read_section(seg, spec, cfg)
        np.savez_compressed(os.path.join(dirs['cache'], f"sec_{m['label']}.npz"), data=a.astype(np.float32))
        plan.append(m); secs.append((a, m))
        print(f"{m['label']}: {m['nt']} x {m['nx']} (time x traces), dt={m['dt'] * 1e3:.2f} ms, "
              f"t0={m['t_start_s']:.3f} s, decim={m['decim']}, dx={m['dx_m']} m")
    save_json(plan, plan_f)
    return secs


# ============================================================================================ preprocessing
def bad_traces(a, lo=0.05, hi=20.0):
    s = a.std(axis=0)
    med = np.median(s[s > 0]) if np.any(s > 0) else 1.0
    return np.where((s < lo * med) | (s > hi * med))[0]


def make_gain(x, dt, mode='none', agc_win=0.5, tpow=1.0):
    """Invertible amplitude gain g (same shape as x): processed = x * g, restored = processed / g."""
    nt = x.shape[0]
    if mode == 'none':
        return np.ones_like(x)
    if mode == 'tpow':
        t = (np.arange(nt) + 1) * dt
        g = np.tile((t / t[-1])[:, None] ** tpow, (1, x.shape[1]))
    elif mode == 'agc':
        from scipy.ndimage import uniform_filter1d
        L = max(3, int(agc_win / dt) | 1)
        rms = np.sqrt(uniform_filter1d(x ** 2, L, axis=0, mode='nearest'))
        pos = rms[rms > 0]
        eps = 1e-3 * np.median(pos) if len(pos) else 1.0
        g = 1.0 / (rms + eps)
    else:
        raise ValueError(mode)
    return g / np.median(g)


def auto_band(x, dt, thr_db=-20.0, flo_min=1.0, fhi_frac=0.4):
    """Band edges where the trace-averaged amplitude spectrum is within `thr_db` of its peak (widened 20 %)."""
    from scipy.ndimage import uniform_filter1d
    X = np.mean(np.abs(np.fft.rfft(x, axis=0)), axis=1)
    f = np.fft.rfftfreq(x.shape[0], dt)
    Xs = uniform_filter1d(X, max(3, len(X) // 100))
    ok = np.where(Xs >= Xs.max() * 10 ** (thr_db / 20))[0]
    fny = 0.5 / dt
    flo = max(flo_min, 0.8 * f[ok[0]]) if len(ok) else flo_min
    fhi = min(fhi_frac * 2 * fny, 1.2 * f[ok[-1]]) if len(ok) else fhi_frac * 2 * fny
    return float(flo), float(fhi)


def prepare(raw, dt, flo, fhi, gain='none', agc_win=0.5, tpow=1.0, gain_from=None):
    if min(raw.shape) < 48:
        raise ValueError(f'section {raw.shape} (time x traces) is smaller than the 48 x 48 patch: choose a longer '
                         'time window (nt_max / t0) or a line with more traces')
    """Upstream preprocess (BP, BP+MF, |CWT| 19th scale) on the gained section + one linear factor k that brings
    the 99th percentile |BP| to FORGE's 94 (LogCosh is scale dependent).  All arrays stay in the gained domain;
    divide by g to return to true amplitudes."""
    from repro.pipeline import preprocess
    g = make_gain(raw if gain_from is None else gain_from, dt, gain, agc_win, tpow)
    rg = raw * g
    BP, BPMF, CWT = preprocess(rg, dt, flo, fhi, fast=True)
    p99 = np.percentile(np.abs(BP), 99)
    k = FORGE_P99 / p99 if p99 > 0 else 1.0
    return dict(raw=rg, BP=BP * k, BPMF=BPMF * k, CWT=CWT, k=k, dt=dt, g=g, flo=flo, fhi=fhi)


def patches(w):
    from repro.pipeline import UPSTREAM as p
    from Utils.fastops import patch_fast
    l1, l2, o1, o2 = p['w1'], p['w2'], p['s1z'], p['s2z']
    xbp = patch_fast(w['BP'], l1, l2, o1, o2, dtype=np.float32)
    xcwt = patch_fast(w['CWT'] / np.max(np.abs(w['CWT'])), l1, l2, o1, o2, dtype=np.float32)
    return xbp, xcwt


# ============================================================================================ network
def build_model(w1=48, w2=48, D1=1024):
    """Identical graph to upstream Utils.DLModel.Train (3 encoder + 3 decoder compact layers, dense output)."""
    import tensorflow
    from tensorflow.keras import layers
    from tensorflow.keras.layers import concatenate, Flatten, Dense
    from tensorflow.keras.models import Model
    from Utils.DLModel import compactlayer
    inp1 = layers.Input(shape=(w1 * w2, 1), name='input_layer1')
    inp2 = layers.Input(shape=(w1 * w2, 1), name='input_layer2')
    D2 = D1 // 2; D3 = D2 // 2
    x = concatenate([inp1, inp2])
    x = compactlayer(x, D1); x = compactlayer(x, D2); x = compactlayer(x, D3)
    x = compactlayer(x, D2); x = compactlayer(x, D1); x = compactlayer(x, D1)
    y = Dense(w1 * w2, activation='linear')(Flatten()(x))
    model = Model(inputs=[inp1, inp2], outputs=[y])
    model.compile(optimizer=tensorflow.keras.optimizers.Adam(), loss=tensorflow.keras.losses.LogCosh(),
                  metrics=['mse'])
    return model


def upstream_lr(epoch, A=50, lr0=1e-3):
    # NB: pass it to LearningRateScheduler as `lambda epoch: upstream_lr(epoch)`.  Keras calls schedule(epoch, lr)
    # when the function accepts two arguments, which would silently put the current LR into `A`.
    if epoch <= A:
        return lr0
    if epoch <= A + 10:
        return lr0 / 2
    if epoch <= A + 30:
        return lr0 / 10
    return lr0 / 20


def _resume_ckpt(model, tf):
    return tf.train.Checkpoint(model=model, optimizer=model.optimizer)


def _build_optimizer(model):
    opt = model.optimizer
    if hasattr(opt, 'build'):
        try:
            opt.build(model.trainable_variables)
        except Exception:
            pass


def _epoch_file(ckdir, e):
    return os.path.join(ckdir, f'epoch_{e:03d}.weights.h5')


def best_weights_path(ckdir, state):
    return _epoch_file(ckdir, state['best_epoch'])


def _free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def _dir_gb(path):
    t = 0
    for dp, _, fns in os.walk(path):
        for f in fns:
            try:
                t += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return t / 1e9


def default_ckpt_budget_gb():
    """Total size allowed for ALL checkpoints of a notebook (models/ folder).  Kaggle keeps at most 20 GB of
    /kaggle/working output; a free Google Drive has 15 GB.  None = unlimited."""
    return {'kaggle': 15.0, 'colab': 10.0}.get(platform())


def make_epoch_callback(ckdir, state, epochs, patience, keep_last=None, min_free_gb=2.0, budget_gb=None):
    """Keras callback run after EVERY epoch:
      * epoch_XXX.weights.h5 (weights of that epoch; the best-loss epoch is never deleted, the upstream
        ModelCheckpoint(save_best_only) is the file named by state['best_epoch'])
      * resume/ = full TF checkpoint (weights + Adam moments + iteration count), replaced atomically
      * upstream early stopping (patience 5 on training loss, min_delta 0) with the counter persisted
      * train_state.json (epoch, best, wait, history) + epochs.csv
    keep_last=None keeps every epoch file; if free disk falls below min_free_gb the oldest non-best epoch files
    are pruned (with a warning) rather than letting the run crash."""
    import tensorflow as tf

    class EpochCheckpoint(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self._t0 = time.time()

        def on_epoch_end(self, epoch, logs=None):
            e = epoch + 1
            loss = float(logs['loss'])
            self.model.save_weights(_epoch_file(ckdir, e))
            if loss < state['best']:
                state.update(best=loss, best_epoch=e, wait=0)
            else:
                state['wait'] += 1
            new, cur = os.path.join(ckdir, 'resume_new'), os.path.join(ckdir, 'resume')
            try:
                shutil.rmtree(new, ignore_errors=True)
                _resume_ckpt(self.model, tf).write(os.path.join(new, 'ckpt'))
                with open(os.path.join(new, 'EPOCH'), 'w') as f:
                    f.write(str(e))
                shutil.rmtree(cur, ignore_errors=True)
                os.replace(new, cur)
                state['resume_epoch'] = e
            except Exception as ex:
                print('  (optimizer state not saved:', ex, ')')
            h = state['history']
            h['epoch'].append(e); h['loss'].append(loss); h['mse'].append(float(logs.get('mse', np.nan)))
            h['lr'].append(float(tf.keras.backend.get_value(self.model.optimizer.learning_rate)))
            h['seconds'].append(time.time() - self._t0)
            state['epoch'] = e
            if (state['wait'] >= patience and epoch > 0) or e >= epochs:
                state['done'] = True
                state['stop_reason'] = 'early_stopping' if e < epochs else 'max_epochs'
                self.model.stop_training = True
            save_json(state, os.path.join(ckdir, 'train_state.json'))
            with open(os.path.join(ckdir, 'epochs.csv'), 'a') as f:
                f.write(f"{e},{loss:.6g},{h['mse'][-1]:.6g},{h['lr'][-1]:.3g},{h['seconds'][-1]:.1f},"
                        f"{int(state['best_epoch'] == e)}\n")
            files = sorted(p for p in os.listdir(ckdir) if p.startswith('epoch_') and p.endswith('.weights.h5'))
            files = [p for p in files if p != f"epoch_{state['best_epoch']:03d}.weights.h5" and p != f'epoch_{e:03d}.weights.h5']
            drop = files[:len(files) - max(keep_last - 1, 0)] if keep_last else []
            low = _free_gb(ckdir) < min_free_gb
            over = budget_gb is not None and _dir_gb(os.path.dirname(ckdir)) > budget_gb
            if (low or over) and files:
                print(f'  !! {"disk almost full" if low else f"checkpoint budget {budget_gb} GB reached"}: '
                      f'pruning older epoch checkpoints of this run (best + latest kept)')
                drop = files
            for p in drop:
                os.remove(os.path.join(ckdir, p))

    return EpochCheckpoint()


def train_dldas(w, tag, model_dir, epochs=100, batch_size=128, patience=5, train_ratio=1.0, seed=0,
                keep_last=None, verbose=2, min_free_gb=2.0, budget_gb='auto'):
    """Self-trained DLDAS on one section (the paper's workflow) with per-epoch checkpoints and resume.
    Returns (model loaded with the best-loss weights, state dict)."""
    import tensorflow as tf
    from repro.pipeline import UPSTREAM as p
    from Utils.DLModel import _PatchBatches
    ckdir = os.path.join(model_dir, tag)
    os.makedirs(ckdir, exist_ok=True)
    sf = os.path.join(ckdir, 'train_state.json')
    state = load_json(sf) or dict(epoch=0, best=float('inf'), best_epoch=0, wait=0, done=False, resume_epoch=0,
                                  history=dict(epoch=[], loss=[], mse=[], lr=[], seconds=[]))
    tf.random.set_seed(seed + state['epoch']); np.random.seed(seed + state['epoch'])
    model = build_model(p['w1'], p['w2'], p['D1'])
    if state['done'] and os.path.exists(best_weights_path(ckdir, state)):
        model.load_weights(best_weights_path(ckdir, state))
        print(f"{tag}: training already finished ({state['epoch']} epochs, best {state['best']:.5g} "
              f"at epoch {state['best_epoch']}) -> best weights loaded")
        return model, state
    if state['epoch'] > 0:
        restored = False
        cur = os.path.join(ckdir, 'resume')
        if os.path.exists(os.path.join(cur, 'EPOCH')) and int(open(os.path.join(cur, 'EPOCH')).read()) == state['epoch']:
            try:
                _build_optimizer(model)
                _resume_ckpt(model, tf).read(os.path.join(cur, 'ckpt')).expect_partial()
                restored = True
            except Exception as ex:
                print('  could not restore optimizer state:', ex)
        if not restored:
            model.load_weights(_epoch_file(ckdir, state['epoch']))
        print(f"{tag}: RESUMING after epoch {state['epoch']} (best {state['best']:.5g} @ {state['best_epoch']}, "
              f"patience counter {state['wait']}, optimizer state {'restored' if restored else 'reset'})")
    else:
        with open(os.path.join(ckdir, 'epochs.csv'), 'w') as f:
            f.write('epoch,loss,mse,lr,seconds,is_best\n')
    n = p['w1'] * p['w2']
    xb, xc = patches(w)
    if train_ratio < 1.0:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(xb), int(round(train_ratio * len(xb))), replace=False))
        xb, xc = xb[idx], xc[idx]
    print(f'{tag}: {len(xb)} training patches of {p["w1"]}x{p["w2"]}, batch {batch_size}, up to {epochs} epochs; '
          f'checkpoint every epoch (~{4 * 21.65:.0f} MB each) -> {ckdir}  [{_free_gb(ckdir):.1f} GB free]', flush=True)
    seq = _PatchBatches(xb.reshape(-1, n, 1), xc.reshape(-1, n, 1), xb, batch_size, shuffle=True,
                        seed=seed + state['epoch'])
    if budget_gb == 'auto':
        budget_gb = default_ckpt_budget_gb()
    cb = make_epoch_callback(ckdir, state, epochs, patience, keep_last, min_free_gb, budget_gb)
    model.fit(seq, epochs=epochs, initial_epoch=state['epoch'], verbose=verbose,
              callbacks=[tf.keras.callbacks.LearningRateScheduler(lambda epoch: upstream_lr(epoch)), cb])
    state['done'] = True
    save_json(state, sf)
    model.load_weights(best_weights_path(ckdir, state))
    return model, state


def predict(model, w):
    from repro.pipeline import UPSTREAM as p
    from Utils.DLModel import _PatchBatches
    from Utils.Utils import patch_inv
    from Utils.fk import fkdip
    n = p['w1'] * p['w2']
    xb, xc = patches(w)
    out = model.predict(_PatchBatches(xb.reshape(-1, n, 1), xc.reshape(-1, n, 1), None, 256, shuffle=False),
                        verbose=0)
    n1, n2 = w['BP'].shape
    rec = np.asarray(patch_inv(np.asarray(out, np.float64).reshape(-1, n).T, n1, n2, p['w1'], p['w2'],
                               p['s1z'], p['s2z']))
    dl = rec / w['k']
    return dict(dl=dl, den=dl - fkdip(dl, 0.02), BP=w['BP'] / w['k'], BPMF=w['BPMF'] / w['k'], raw=w['raw'],
                g=w['g'])


def model_size_mb(model):
    return sum(np.prod(v.shape) for v in model.weights) * 4 / 1e6


# ============================================================================================ metrics
def snr_db(ref, est):
    return float(10 * np.log10(np.sum(ref ** 2) / (np.sum((ref - est) ** 2) + 1e-30)))


def leakage(noisy, den):
    from repro.analysis import leakage_metrics
    return leakage_metrics(noisy, den)


def verify_clean(clean, dt, path=None):
    """Checks that the synthetic section is a usable noise-free reference before noise is added."""
    from scipy.ndimage import uniform_filter1d
    a = clean
    rms_tr = a.std(axis=0)
    zero = float(np.mean(rms_tr == 0))
    x0, x1 = a[:, :-1], a[:, 1:]
    num = np.sum(x0 * x1, axis=0); den = np.sqrt(np.sum(x0 ** 2, axis=0) * np.sum(x1 ** 2, axis=0)) + 1e-30
    adj = num / den
    flo, fhi = auto_band(a, dt)
    hi = np.fft.rfftfreq(a.shape[0], dt) > 0.45 / dt
    X = np.mean(np.abs(np.fft.rfft(a, axis=0)), axis=1)
    hf_ratio = float(X[hi].sum() / X.sum()) if hi.any() else 0.0
    r = dict(finite=bool(np.all(np.isfinite(a))), shape=list(a.shape), rms=float(a.std()), max_abs=float(np.abs(a).max()),
             zero_trace_fraction=zero, mean_adjacent_trace_corr=float(np.mean(adj[rms_tr[:-1] > 0])),
             median_adjacent_trace_corr=float(np.median(adj[rms_tr[:-1] > 0])), band_minus20dB_Hz=[flo, fhi],
             energy_fraction_above_0p9_nyquist=hf_ratio)
    r['looks_clean'] = bool(r['finite'] and zero < 0.2 and r['median_adjacent_trace_corr'] > 0.5 and hf_ratio < 0.05)
    print(json.dumps(r, indent=1))
    if not r['looks_clean']:
        print('!! the reference does not look noise-free / laterally coherent: check the section before using it')
    if path:
        import matplotlib.pyplot as plt
        f = np.fft.rfftfreq(a.shape[0], dt)
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        c = np.percentile(np.abs(a), 99)
        ax[0].imshow(a, aspect='auto', cmap='gray_r', vmin=-c, vmax=c, extent=[0, a.shape[1], a.shape[0] * dt, 0])
        ax[0].set_title('clean reference'); ax[0].set_xlabel('Trace'); ax[0].set_ylabel('Time (s)')
        ax[1].semilogy(f, X / X.max()); ax[1].axvspan(flo, fhi, alpha=0.2); ax[1].set_xlabel('Frequency (Hz)')
        ax[1].set_title('mean amplitude spectrum'); ax[1].grid()
        ax[2].plot(adj); ax[2].set_ylim(-1, 1); ax[2].set_title('adjacent-trace correlation'); ax[2].set_xlabel('Trace')
        fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    return r


def add_noise(clean, case, seed=0):
    """case: dict(name, random_snr_db=None|float, erratic_frac=0, erratic_amp=5, band=None|(flo,fhi,dt)).
    Random noise is scaled to the requested SNR w.r.t. the clean section; erratic noise = whole high-amplitude
    noisy traces (like DAS / bad-geophone vertical noise)."""
    rng = np.random.default_rng(seed)
    nt, nx = clean.shape
    ps = np.mean(clean ** 2)
    noise = np.zeros_like(clean)
    if case.get('random_snr_db') is not None:
        n = rng.standard_normal((nt, nx))
        if case.get('band'):
            from Utils.bp import bandpass
            flo, fhi, dt = case['band']
            n = bandpass(n, dt, flo, fhi, 6, 6, 0, 0)
        n *= np.sqrt(ps / np.mean(n ** 2) / 10 ** (case['random_snr_db'] / 10))
        noise += n
    if case.get('erratic_frac', 0) > 0:
        m = max(1, int(round(case['erratic_frac'] * nx)))
        cols = rng.choice(nx, m, replace=False)
        noise[:, cols] += case.get('erratic_amp', 5) * np.sqrt(ps) * rng.standard_normal((nt, m))
    noisy = clean + noise
    return noisy, dict(input_snr_db=snr_db(clean, noisy))


# ============================================================================================ export
def write_segy(path, data, dt, first_trace=1):
    """Minimal SEG-Y rev1 (IEEE float32, big-endian) of a (nt, nx) section, for sharing the data used."""
    nt, nx = data.shape
    text = ('C 1 DLDAS seismic section exported by dldas_seismic.py'.ljust(3200)).encode('cp037')
    bh = np.zeros(400, np.uint8)
    struct = lambda o, v, t: bh.__setitem__(slice(o, o + np.dtype(t).itemsize), np.frombuffer(np.array(v, t).tobytes(), np.uint8))
    struct(12, 1, '>i2'); struct(16, int(round(dt * 1e6)), '>u2'); struct(20, nt, '>u2'); struct(24, 5, '>i2')
    struct(28, 1, '>i2'); struct(54, 1, '>i2'); struct(300, 256, '>u2'); struct(302, 1, '>i2')
    tr = np.zeros((nx, 240 + 4 * nt), np.uint8)
    hdr = np.zeros((nx, 240), np.uint8)
    seq = np.arange(first_trace, first_trace + nx, dtype='>i4').view(np.uint8).reshape(nx, 4)
    hdr[:, 0:4] = seq; hdr[:, 4:8] = seq; hdr[:, 20:24] = seq
    hdr[:, 28:30] = np.frombuffer(np.array(1, '>i2').tobytes(), np.uint8)
    hdr[:, 114:116] = np.frombuffer(np.array(nt, '>u2').tobytes(), np.uint8)
    hdr[:, 116:118] = np.frombuffer(np.array(int(round(dt * 1e6)), '>u2').tobytes(), np.uint8)
    tr[:, :240] = hdr
    tr[:, 240:] = np.ascontiguousarray(data.T.astype('>f4')).view(np.uint8).reshape(nx, 4 * nt)
    with open(path, 'wb') as f:
        f.write(text); f.write(bh.tobytes()); f.write(tr.tobytes())


# ============================================================================================ figures
def qc_figure(w, meta, path, title):
    import matplotlib.pyplot as plt
    from repro import analysis as A
    dt = w['dt']
    fig, axs = plt.subplots(1, 5, figsize=(22, 4.2))
    A.section(axs[0], w['raw'], 'input (gained)' if np.any(w['g'] != 1) else 'input', dt, np.percentile(np.abs(w['raw']), 99))
    c = np.percentile(np.abs(w['BP']), 99)
    A.section(axs[1], w['BP'], f"BP {w['flo']:.1f}-{w['fhi']:.1f} Hz (x k)", dt, c)
    A.section(axs[2], w['BPMF'], 'BP + MF (x k)', dt, c)
    axs[3].imshow(w['CWT'], aspect='auto', cmap='viridis', extent=[0, w['CWT'].shape[1], w['CWT'].shape[0] * dt, 0])
    axs[3].set_title('|CWT| guide (19th scale)')
    f = np.fft.rfftfreq(w['raw'].shape[0], dt)
    for name, d in (('input', w['raw']), ('BP', w['BP'] / w['k'])):
        X = np.mean(np.abs(np.fft.rfft(d, axis=0)), axis=1)
        axs[4].semilogy(f, X / X.max(), label=name)
    axs[4].axvspan(w['flo'], w['fhi'], alpha=0.15); axs[4].legend(); axs[4].grid(); axs[4].set_xlabel('Frequency (Hz)')
    axs[4].set_title('mean amplitude spectrum')
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def loss_figure(states, path, title):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for name, st in states.items():
        h = st['history']
        ax.semilogy(h['epoch'], h['loss'], '.-', label=f"{name} (best ep {st['best_epoch']})")
    ax.set_xlabel('epoch'); ax.set_ylabel('LogCosh (training)'); ax.grid(); ax.legend(fontsize=7); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def show(path):
    try:
        from IPython.display import Image, display
        display(Image(path))
    except Exception:
        print('figure:', path)


# ============================================================================================ drivers
def _save_result(dirs, tag, arrays):
    np.savez_compressed(os.path.join(dirs['results'], f'{tag}.npz'), **{k: np.asarray(v, np.float32) for k, v in arrays.items()})


def run_real(sections, cfg, dirs, metrics, fk_final=None):
    """Field data: unsupervised (no ground truth).  Mode A = self-trained per section (the paper);
    Mode B = the model trained on section 0 applied to the other, unseen sections."""
    from repro import analysis as A
    tr = cfg.get('train', {})
    keep_last = tr.get('keep_last')
    states, models_w = {}, {}
    W = []
    for raw, meta in sections:
        bad = bad_traces(raw)
        if len(bad):
            print(meta['label'], 'zeroing bad/dead traces', bad.tolist()[:20], '...' if len(bad) > 20 else '')
            raw = raw.copy(); raw[:, bad] = 0.0
        gain = cfg.get('gain', 'auto')
        if gain == 'auto':
            gain = 'agc' if meta['geometry'] == 'shot' else 'none'
        flo, fhi = cfg.get('flo'), cfg.get('fhi')
        if flo is None or fhi is None:
            g0 = make_gain(raw, meta['dt'], gain, cfg.get('agc_win', 0.5), cfg.get('tpow', 1.0))
            a_lo, a_hi = auto_band(raw * g0, meta['dt'], cfg.get('band_thr_db', -20), cfg.get('flo_min', 1.0))
            flo = a_lo if flo is None else flo; fhi = a_hi if fhi is None else fhi
        w = prepare(raw, meta['dt'], flo, fhi, gain, cfg.get('agc_win', 0.5), cfg.get('tpow', 1.0))
        meta.update(gain=gain, flo=flo, fhi=fhi, k=w['k'], bad_traces=bad.tolist())
        W.append((w, meta))
        p = os.path.join(dirs['results'], f"qc_{meta['label']}.png")
        qc_figure(w, meta, p, f"{cfg['title']} - {meta['label']}: QC (gain={gain})"); show(p)
    use_fk = fk_final if fk_final is not None else cfg.get('fk_final', 'auto')
    for i, (w, meta) in enumerate(W):
        tag = f"{cfg['name']}_{meta['label']}"
        if i > 0 and not cfg.get('mode_a_all', True):
            continue
        model, st = train_dldas(w, tag, dirs['models'], epochs=tr.get('epochs', 100), batch_size=tr.get('batch_size', 128),
                                patience=tr.get('patience', 5), train_ratio=tr.get('train_ratio', 1.0),
                                seed=tr.get('seed', 0), keep_last=keep_last, verbose=tr.get('verbose', 2),
                                budget_gb=tr.get('ckpt_budget_gb', 'auto'))
        states[meta['label']] = st
        r = predict(model, w)
        fk = (meta['geometry'] == 'shot') if use_fk == 'auto' else bool(use_fk)
        final = r['den'] if fk else r['dl']
        metrics[tag] = dict(mode='A_self_trained', section=meta, epochs=st['epoch'], best_epoch=st['best_epoch'],
                            best_loss=st['best'], fit_seconds=float(sum(st['history']['seconds'])),
                            final_output='DLDAS + f-k dip' if fk else 'DLDAS network only',
                            dl_vs_BP=A.leakage_metrics(r['BP'], r['dl']), den_vs_BP=A.leakage_metrics(r['BP'], r['den']),
                            BPMF_vs_BP=A.leakage_metrics(r['BP'], r['BPMF']))
        _save_result(dirs, tag, dict(raw_gained=r['raw'], BP=r['BP'], BPMF=r['BPMF'], dl=r['dl'], den_fk=r['den'], gain=r['g']))
        write_segy(os.path.join(dirs['results'], f'{tag}_input_BP.sgy'), r['BP'] / r['g'], meta['dt'])
        write_segy(os.path.join(dirs['results'], f'{tag}_denoised.sgy'), final / r['g'], meta['dt'])
        fig = os.path.join(dirs['results'], f'{tag}.png')
        A.compare_figure([('BP + MF (no DL)', r['BPMF']), ('DLDAS network', r['dl']), ('DLDAS + f-k dip (paper)', r['den'])],
                         r['BP'], meta['dt'], fig, f"{cfg['title']} {meta['label']} - Mode A (self-trained)",
                         fmax=meta['fhi'] * 1.3)
        show(fig)
        j = r['BP'].shape[1] // 2
        tf_ = os.path.join(dirs['results'], f'{tag}_trace{j}.png')
        A.trace_figure([('BP input', r['BP'][:, j]), ('DLDAS', final[:, j]), ('removed', r['BP'][:, j] - final[:, j])],
                       meta['dt'], tf_, f'{tag}: trace {j}', fmax=meta['fhi'] * 1.2)
        print(tag, json.dumps({k: metrics[tag][k] for k in ('epochs', 'best_epoch', 'best_loss')}),
              '\n  leakage (dl):', json.dumps(metrics[tag]['dl_vs_BP']), flush=True)
        save_json(metrics, os.path.join(dirs['results'], 'metrics.json'))
        if i == 0:
            models_w['A0'] = model
    if len(W) > 1 and 'A0' in models_w:
        model = models_w['A0']
        for w, meta in W[1:]:
            tag = f"{cfg['name']}_{meta['label']}_crossB"
            r = predict(model, w)
            metrics[tag] = dict(mode=f"B_model_from_{W[0][1]['label']}", section=meta,
                                dl_vs_BP=A.leakage_metrics(r['BP'], r['dl']), den_vs_BP=A.leakage_metrics(r['BP'], r['den']))
            _save_result(dirs, tag, dict(dl=r['dl'], den_fk=r['den']))
            fig = os.path.join(dirs['results'], f'{tag}.png')
            A.compare_figure([('DLDAS network', r['dl']), ('DLDAS + f-k dip', r['den'])], r['BP'], meta['dt'], fig,
                             f"{cfg['title']} {meta['label']} - Mode B (model trained on {W[0][1]['label']}, unseen section)",
                             fmax=meta['fhi'] * 1.3)
            show(fig)
        save_json(metrics, os.path.join(dirs['results'], 'metrics.json'))
    if states:
        p = os.path.join(dirs['results'], 'loss_curves.png'); loss_figure(states, p, cfg['title']); show(p)
    return metrics


def run_synthetic(sections, cfg, dirs, metrics):
    """Synthetic data: clean reference -> verified -> noise added -> DLDAS -> SNR vs the known clean section."""
    from repro import analysis as A
    tr = cfg.get('train', {})
    states = {}
    clean, meta = sections[0]
    ver = verify_clean(clean, meta['dt'], os.path.join(dirs['results'], 'clean_reference_check.png'))
    show(os.path.join(dirs['results'], 'clean_reference_check.png'))
    metrics['clean_reference_check'] = ver
    gain = cfg.get('gain', 'auto')
    if gain == 'auto':
        gain = 'tpow' if meta['geometry'] == 'shot' else 'none'
    flo, fhi = cfg.get('flo'), cfg.get('fhi')
    a_lo, a_hi = auto_band(clean, meta['dt'], cfg.get('band_thr_db', -20), cfg.get('flo_min', 1.0))
    flo = a_lo if flo is None else flo; fhi = a_hi if fhi is None else fhi
    print(f'band from the clean spectrum: {flo:.1f}-{fhi:.1f} Hz; gain={gain}')
    from Utils.bp import bandpass
    clean_bl = bandpass(clean, meta['dt'], flo, fhi, 6, 6, 0, 0)     # band-limited clean = what the network can recover
    use_fk = cfg.get('fk_final', 'auto')
    fk = (meta['geometry'] == 'shot') if use_fk == 'auto' else bool(use_fk)
    for ci, case in enumerate(cfg['noise_cases']):
        tag = f"{cfg['name']}_{case['name']}"
        noisy, info = add_noise(clean, case, seed=tr.get('seed', 0) + 17 * ci)
        w = prepare(noisy, meta['dt'], flo, fhi, gain, cfg.get('agc_win', 0.5), cfg.get('tpow', 1.0))
        if ci == 0:
            p = os.path.join(dirs['results'], f'qc_{tag}.png'); qc_figure(w, meta, p, f"{cfg['title']} {case['name']}: QC"); show(p)
        model, st = train_dldas(w, tag, dirs['models'], epochs=tr.get('epochs', 100), batch_size=tr.get('batch_size', 128),
                                patience=tr.get('patience', 5), train_ratio=tr.get('train_ratio', 1.0),
                                seed=tr.get('seed', 0), keep_last=tr.get('keep_last'), verbose=tr.get('verbose', 2),
                                budget_gb=tr.get('ckpt_budget_gb', 'auto'))
        states[case['name']] = st
        r = predict(model, w)
        gi = 1.0 / w['g']
        out = {'noisy': noisy, 'BP': r['BP'] * gi, 'BP+MF': r['BPMF'] * gi, 'DLDAS': r['dl'] * gi,
               'DLDAS+fk': r['den'] * gi}
        snr = {k: snr_db(clean, v) for k, v in out.items()}
        snr_bl = {k: snr_db(clean_bl, v) for k, v in out.items()}
        metrics[tag] = dict(mode='A_self_trained', case=case, section=dict(meta, gain=gain, flo=flo, fhi=fhi, k=w['k']),
                            input_snr_db=info['input_snr_db'], snr_db_vs_clean=snr, snr_db_vs_bandlimited_clean=snr_bl,
                            final_output='DLDAS + f-k dip' if fk else 'DLDAS network only',
                            leakage_dl=A.leakage_metrics(noisy, out['DLDAS']),
                            leakage_den=A.leakage_metrics(noisy, out['DLDAS+fk']),
                            epochs=st['epoch'], best_epoch=st['best_epoch'], best_loss=st['best'],
                            fit_seconds=float(sum(st['history']['seconds'])))
        _save_result(dirs, tag, dict(clean=clean, noisy=noisy, BP=out['BP'], BPMF=out['BP+MF'], dl=out['DLDAS'],
                                     den_fk=out['DLDAS+fk']))
        if ci == 0:
            write_segy(os.path.join(dirs['results'], f"{cfg['name']}_clean.sgy"), clean, meta['dt'])
        write_segy(os.path.join(dirs['results'], f'{tag}_noisy.sgy'), noisy, meta['dt'])
        write_segy(os.path.join(dirs['results'], f'{tag}_denoised.sgy'), out['DLDAS+fk' if fk else 'DLDAS'], meta['dt'])
        disp = lambda d: d * w['g']     # display in the processing (gained) domain
        fig = os.path.join(dirs['results'], f'{tag}.png')
        A.compare_figure([('Clean reference', disp(clean)), ('BP + MF', r['BPMF']),
                          (f"DLDAS ({snr['DLDAS']:.1f} dB)", r['dl']), (f"DLDAS + f-k ({snr['DLDAS+fk']:.1f} dB)", r['den'])],
                         disp(noisy), meta['dt'], fig,
                         f"{cfg['title']} - {case['name']} (input {info['input_snr_db']:.1f} dB)", fmax=fhi * 1.3)
        show(fig)
        j = clean.shape[1] // 2
        A.trace_figure([('clean', clean[:, j]), ('noisy', noisy[:, j]), ('DLDAS', out['DLDAS'][:, j])], meta['dt'],
                       os.path.join(dirs['results'], f'{tag}_trace{j}.png'), f'{tag}: trace {j}', fmax=fhi * 1.2)
        print(tag, 'SNR (dB) vs clean:', json.dumps({k: round(v, 2) for k, v in snr.items()}), flush=True)
        save_json(metrics, os.path.join(dirs['results'], 'metrics.json'))
    if states:
        p = os.path.join(dirs['results'], 'loss_curves.png'); loss_figure(states, p, cfg['title']); show(p)
    return metrics


def summary_table(metrics, path=None):
    rows = []
    for tag, m in metrics.items():
        if 'snr_db_vs_clean' in m:
            s = m['snr_db_vs_clean']
            rows.append(f"{tag:40s} in {m['input_snr_db']:6.2f} dB | BP {s['BP']:6.2f} | BP+MF {s['BP+MF']:6.2f} | "
                        f"DLDAS {s['DLDAS']:6.2f} | DLDAS+fk {s['DLDAS+fk']:6.2f} | LS {m['leakage_dl']['mean_abs_local_similarity']:.3f}"
                        f" | ep {m['epochs']} (best {m['best_epoch']})")
        elif 'dl_vs_BP' in m:
            a, b = m['dl_vs_BP'], m['den_vs_BP']
            rows.append(f"{tag:40s} {m['mode'][:22]:22s} | meanLS dl {a['mean_abs_local_similarity']:.4f} fk {b['mean_abs_local_similarity']:.4f}"
                        f" | corr {a['global_correlation_signal_noise']:+.3f} | E_removed dl {a['energy_ratio_removed']:.3f}"
                        f" fk {b['energy_ratio_removed']:.3f}")
    txt = '\n'.join(rows)
    print(txt)
    if path:
        with open(path, 'w') as f:
            f.write(txt + '\n')
    return txt


def package_results(dirs, name):
    """Zip results + cache (sections used) + logs (not the model checkpoints) for download / submission."""
    out = os.path.join(os.path.dirname(dirs['root']), f'{name}_results_package')
    tmp = os.path.join(default_scratch(), f'{name}_pkg')
    shutil.rmtree(tmp, ignore_errors=True)
    for k in ('results', 'cache', 'logs'):
        shutil.copytree(dirs[k], os.path.join(tmp, k), ignore=shutil.ignore_patterns('headers.npy'))
    for f in os.listdir(dirs['models']):
        src = os.path.join(dirs['models'], f)
        if os.path.isdir(src):
            os.makedirs(os.path.join(tmp, 'models', f), exist_ok=True)
            for g in ('train_state.json', 'epochs.csv'):
                if os.path.exists(os.path.join(src, g)):
                    shutil.copy(os.path.join(src, g), os.path.join(tmp, 'models', f, g))
    z = shutil.make_archive(out, 'zip', tmp)
    print('package:', z, f'{os.path.getsize(z) / 1e6:.1f} MB')
    return z
