import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from preProcess import select_CPSC_records

# CPSC 2018 as redistributed by the PhysioNet/CinC Challenge 2020 (same record names, WFDB .mat/.hea).
BASE_URL = "https://physionet.org/files/challenge-2020/1.0.2/training/cpsc_2018/g{}/{}.{}"
OUT_DIR = "./dataset/CPSC/raw_ECGdata"


def record_group(name):
    # g1 holds A0001-A1000, g2 holds A1001-A2000, ...
    return (int(name[1:]) - 1) // 1000 + 1


def fetch(name):
    for ext in ("mat", "hea"):
        path = os.path.join(OUT_DIR, "{}.{}".format(name, ext))
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        url = BASE_URL.format(record_group(name), name, ext)
        tmp_path = path + ".part"
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, path)
    return name


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    Y_list = select_CPSC_records()
    names = [name for group in Y_list for name in group]
    print("records to download:", len(names))

    failed = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(fetch, name): name for name in names}
        for i, future in enumerate(futures):
            try:
                future.result()
            except Exception as e:
                failed.append(futures[future])
                print("failed:", futures[future], e)
            if (i + 1) % 100 == 0:
                print("{}/{}".format(i + 1, len(names)))

    print("done, failed:", failed)
    sys.exit(1 if failed else 0)
