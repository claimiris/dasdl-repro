"""
download_bp2004.py -- fetch the 2004 BP velocity-estimation benchmark (Billette & Brandsberg-Dahl, 2005) from the
SEG open-data bucket (public, no login).  Standard library only, so it runs locally, on Colab and on Kaggle.

  * 1,348 modelled 2-D shot gathers in 7 gzipped SEG-Y parts (8.06 GB compressed) + the exact P-velocity model
  * resumable (HTTP Range); each file is checked against the server's Content-Length
  * optional --gunzip writes the .segy next to the .gz (dldas_seismic.obtain_segy also does this on demand)
  * prints the SEG-Y textual/binary header of the first part read straight from the .gz stream, so shot spacing,
    receivers, dt and ns can be confirmed without decompressing the whole file

Terms: BP's terms of use apply (attribution, keep BP's original notice with the data).  The README / terms files
are not exposed by the bucket; copy the notice from the SEG wiki page
https://wiki.seg.org/wiki/2004_BP_velocity_estimation_benchmark_model into DATA_DIR/BP_TERMS.txt by hand.

usage:
  python download_bp2004.py                     # velocity model + shots 601-800 (centre of the model)
  python download_bp2004.py --parts 1 4         # parts by number (1 = shots 1-200 ... 7 = shots 1201-1348)
  python download_bp2004.py --all --gunzip
  python download_bp2004.py --dest /content/drive/MyDrive/bp2004
"""
import argparse
import gzip
import os
import struct
import sys
import time
import urllib.request

BASE = 'https://s3.amazonaws.com/open.source.geoscience/open_data/bpvelanal2004/'
PARTS = ['shots0001_0200', 'shots0201_0400', 'shots0401_0600', 'shots0601_0800',
         'shots0801_1000', 'shots1001_1200', 'shots1201_1348']
VELOCITY = 'vel_z6.25m_x12.5m_exact.segy.gz'
DEFAULT_PARTS = [4]          # shots 601-800: the middle of the model, contains the default 'auto' shot
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), 'data', 'bp2004')


def remote_size(url):
    req = urllib.request.Request(url, method='HEAD')
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers['Content-Length'])


CHUNK = 32 << 20


def _get_range(url, a, b, retries=8):
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}'})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise IOError(f'HTTP {r.status} (no range support)')
                d = r.read()
            if len(d) == b - a + 1:
                return d
            raise IOError(f'short read {len(d)} of {b - a + 1}')
        except Exception as e:      # noqa: BLE001 - network errors of all kinds are retried
            if attempt == retries:
                raise
            time.sleep(5 * attempt)


def fetch_parallel(url, dest_dir, workers=12):
    """Ranged download with `workers` connections (per-connection S3 throughput can be very low).  Finished
    chunks are recorded in <file>.chunks, so an interrupted run resumes without re-fetching them."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    out = os.path.join(dest_dir, url.rsplit('/', 1)[-1])
    total = remote_size(url)
    if os.path.exists(out) and os.path.getsize(out) == total:
        print(f'ok (already complete)  {os.path.basename(out)}  {total / 1e9:.2f} GB', flush=True)
        return out
    part, log = out + '.pchunks', out + '.chunks'
    done = set()
    if os.path.exists(part) and os.path.exists(log):
        with open(log) as f:
            done = {int(x) for x in f.read().split()}
    else:
        with open(part, 'wb') as f:
            f.truncate(total)
        open(log, 'w').close()
    todo = [i for i in range((total + CHUNK - 1) // CHUNK) if i not in done]
    print(f'downloading {os.path.basename(out)}  {total / 1e9:.2f} GB, {len(todo)} chunks to fetch '
          f'({len(done)} already done), {workers} connections', flush=True)
    lock = threading.Lock()
    t0 = last = time.time(); got = 0

    def job(i):
        a = i * CHUNK
        d = _get_range(url, a, min(total, a + CHUNK) - 1)
        with lock:
            with open(part, 'r+b') as f:
                f.seek(a); f.write(d)
            with open(log, 'a') as f:
                f.write(f'{i}\n')
        return len(d)

    with ThreadPoolExecutor(workers) as ex:
        for fu in as_completed([ex.submit(job, i) for i in todo]):
            got += fu.result()
            if time.time() - last > 60:
                last = time.time()
                n_done = len(done) * CHUNK + got
                print(f'  {os.path.basename(out)}  {min(n_done, total) / 1e9:.2f} / {total / 1e9:.2f} GB  '
                      f'{got / 1e6 / (last - t0):.1f} MB/s', flush=True)
    os.replace(part, out); os.remove(log)
    print(f'ok  {os.path.basename(out)}  {total / 1e9:.2f} GB  ({got / 1e6 / max(1, time.time() - t0):.1f} MB/s)', flush=True)
    return out


def verify_gzip(path):
    """Full CRC-32 check of a .gz (reads the whole stream once, writes nothing)."""
    t0 = time.time()
    with gzip.open(path, 'rb') as f:
        while f.read(1 << 24):
            pass
    print(f'gzip CRC ok  {os.path.basename(path)}  ({time.time() - t0:.0f} s)', flush=True)


def fetch(url, dest_dir, retries=5):
    out = os.path.join(dest_dir, url.rsplit('/', 1)[-1])
    total = remote_size(url)
    if os.path.exists(out) and os.path.getsize(out) == total:
        print(f'ok (already complete)  {os.path.basename(out)}  {total / 1e9:.2f} GB', flush=True)
        return out
    part = out + '.part'
    for attempt in range(1, retries + 1):
        done = os.path.getsize(part) if os.path.exists(part) else 0
        if done > total:
            os.remove(part); done = 0
        req = urllib.request.Request(url, headers={'Range': f'bytes={done}-'} if done else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if done and r.status != 206:
                    done = 0
                print(f'{"resuming" if done else "downloading"} {os.path.basename(out)}  '
                      f'{done / 1e9:.2f} / {total / 1e9:.2f} GB', flush=True)
                t0 = last = time.time(); got = 0
                with open(part, 'ab' if done else 'wb') as f:
                    while True:
                        c = r.read(1 << 22)
                        if not c:
                            break
                        f.write(c); got += len(c)
                        if time.time() - last > 30:
                            last = time.time()
                            print(f'  {(done + got) / 1e9:.2f} / {total / 1e9:.2f} GB  '
                                  f'{got / 1e6 / (last - t0):.1f} MB/s', flush=True)
        except (OSError, urllib.error.URLError) as e:
            print(f'  attempt {attempt}: {e}; retrying in {10 * attempt} s', flush=True)
            time.sleep(10 * attempt)
            continue
        if os.path.getsize(part) == total:
            os.replace(part, out)
            print(f'ok  {os.path.basename(out)}  {total / 1e9:.2f} GB', flush=True)
            return out
    raise IOError(f'{url}: incomplete after {retries} attempts; run the script again to resume')


def gunzip(path):
    out = path[:-3]
    with open(path, 'rb') as f:
        f.seek(-4, os.SEEK_END)
        isize = struct.unpack('<I', f.read(4))[0]
    if os.path.exists(out) and os.path.getsize(out) % (1 << 32) == isize:
        return out
    print('decompressing', os.path.basename(path), flush=True)
    with gzip.open(path, 'rb') as fi, open(out + '.part', 'wb') as fo:
        while True:
            c = fi.read(1 << 24)
            if not c:
                break
            fo.write(c)
    os.replace(out + '.part', out)
    print(f'  -> {out}  {os.path.getsize(out) / 1e9:.2f} GB', flush=True)
    return out


def peek_headers(path, n_traces=3):
    """Textual + binary + first trace headers read from the start of the gzip stream (no full decompression)."""
    with gzip.open(path, 'rb') as f:
        head = f.read(3600 + n_traces * 240 + 8)
    txt = head[:3200]
    ebc, asc = txt.decode('cp037', 'replace'), txt.decode('latin-1', 'replace')
    t = ebc if sum(ch.isalnum() for ch in ebc) > sum(ch.isalnum() for ch in asc) else asc
    print('\n=== textual header ===')
    print('\n'.join(t[i:i + 80].rstrip() for i in range(0, 3200, 80) if t[i:i + 80].strip()))
    bh = head[3200:3600]
    e = '>' if struct.unpack('>h', bh[24:26])[0] in (1, 2, 3, 5, 8) else '<'
    dt_us, ns, fmt = struct.unpack(e + 'H', bh[16:18])[0], struct.unpack(e + 'H', bh[20:22])[0], struct.unpack(e + 'h', bh[24:26])[0]
    print(f'\n=== binary header ===\ndt = {dt_us} us, ns = {ns}, format = {fmt}, {"big" if e == ">" else "little"}-endian')
    th = head[3600:3840]
    g = lambda o: struct.unpack(e + 'i', th[o:o + 4])[0]
    s = struct.unpack(e + 'h', th[70:72])[0] or 1
    sc = (lambda v: v / abs(s)) if s < 0 else (lambda v: v * s)
    print(f'first trace: FFID {g(8)}  channel {g(12)}  offset {g(36)}  SourceX {sc(g(72))}  GroupX {sc(g(80))}  '
          f'ns {struct.unpack(e + "H", th[114:116])[0]}  dt {struct.unpack(e + "H", th[116:118])[0]} us')
    trace_bytes = 240 + ns * (2 if fmt == 3 else 4)
    if len(head) >= 3600 + 2 * trace_bytes:
        th2 = head[3600 + trace_bytes:3600 + trace_bytes + 240]
        g2 = lambda o: struct.unpack(e + 'i', th2[o:o + 4])[0]
        print(f'second trace: GroupX {sc(g2(80))} -> receiver spacing {sc(g2(80)) - sc(g(80))}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dest', default=DATA_DIR)
    ap.add_argument('--parts', type=int, nargs='+', default=DEFAULT_PARTS, help='1..7')
    ap.add_argument('--all', action='store_true', help='all 7 parts (8.06 GB compressed)')
    ap.add_argument('--no-velocity', action='store_true')
    ap.add_argument('--gunzip', action='store_true', help='also write the decompressed .segy')
    ap.add_argument('--workers', type=int, default=12, help='parallel connections per file (1 = single stream)')
    ap.add_argument('--verify', action='store_true', help='full gzip CRC check of every file after download')
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    parts = range(1, 8) if a.all else a.parts
    names = ([] if a.no_velocity else [VELOCITY]) + [PARTS[p - 1] + '.segy.gz' for p in parts]
    print('destination:', os.path.abspath(a.dest))
    get = fetch if a.workers <= 1 else (lambda u, d: fetch_parallel(u, d, a.workers))
    paths = [get(BASE + n, a.dest) for n in names]
    if a.verify:
        for p in paths:
            verify_gzip(p)
    shots = [p for p in paths if os.path.basename(p).startswith('shots')]
    if shots:
        peek_headers(shots[0])
    if a.gunzip:
        for p in paths:
            gunzip(p)
    if not os.path.exists(os.path.join(a.dest, 'BP_TERMS.txt')):
        print('\nreminder: copy BP\'s terms of use from the SEG wiki page into', os.path.join(a.dest, 'BP_TERMS.txt'))


if __name__ == '__main__':
    sys.exit(main())
