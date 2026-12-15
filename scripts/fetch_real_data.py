"""Build data/phishpro_urls.csv (dataset: phishpro-urls) from live public feeds.

Run manually, not in CI. The output is tracked in git; rerun to refresh it.

Phishing URLs: PhishTank verified+online bulk file (Cisco Talos), no API
key needed for occasional downloads:
https://data.phishtank.com/data/online-valid.csv.gz
(The data.phishtank.com CSV at phishtank.org/phishtank.csv needs a key.)

Legitimate URLs: seeded random sample of Tranco top-1m domains
(https://tranco-list.eu/top-1m.csv.zip) turned into root URLs
(https://<domain>/). The output CSV is gitignored: regenerate it locally
with this script instead of committing third-party data. Sources and
access date are printed so runs stay citable; see README "Real-data mode".

Usage: python scripts/fetch_real_data.py [--max-per-class 4000]
"""

import argparse
import csv
import gzip
import io
import random
import sys
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlparse

PHISHTANK_URL = "https://data.phishtank.com/data/online-valid.csv.gz"
TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"
TRANCO_ID_URL = "https://tranco-list.eu/top-1m-id"
# PhishTank asks for a descriptive User-Agent.
HEADERS = {"User-Agent": "phishpro/0.1 (educational)"}
SEED = 42


def fetch_bytes(url):
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def fetch_phishing_urls(rng):
    raw = gzip.decompress(fetch_bytes(PHISHTANK_URL))
    rows = list(
        csv.DictReader(io.StringIO(raw.decode("utf-8", "replace")))
    )
    urls = []
    seen = set()
    for row in rows:
        url = (row.get("url") or "").strip()
        if (
            url.startswith(("http://", "https://"))
            and 12 <= len(url) <= 300
            and urlparse(url).hostname
            and url not in seen
        ):
            seen.add(url)
            urls.append(url)
    print(f"PhishTank pool: {len(urls)} usable URLs (of {len(rows)} rows)")
    rng.shuffle(urls)
    return urls


def fetch_legitimate_domains(rng, sample_size):
    archive = zipfile.ZipFile(io.BytesIO(fetch_bytes(TRANCO_URL)))
    text = archive.read("top-1m.csv").decode("utf-8", "replace")
    domains = []
    for line in text.splitlines():
        _, _, domain = line.partition(",")
        domain = domain.strip().lower()
        if (
            domain.isascii()
            and "." in domain
            and len(domain.rsplit(".", 1)[-1]) >= 2
            and " " not in domain
            and not domain.endswith(".internal")
        ):
            domains.append(domain)
    sampled = rng.sample(domains, k=min(sample_size, len(domains)))
    return [f"https://{domain}/" for domain in sampled]


def hostname(url):
    return urlparse(url).hostname or ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-per-class", type=int, default=4000)
    args = parser.parse_args()
    rng = random.Random(SEED)

    phishing = fetch_phishing_urls(rng)
    legitimate = fetch_legitimate_domains(rng, sample_size=20000)

    # Decontaminate: a host that is both sampled-legit and phishing (e.g. a
    # compromised legit site) is label noise — drop it from both sides.
    phishing_hosts = {hostname(u) for u in phishing[:6000]}
    legitimate = [
        u for u in legitimate if hostname(u) not in phishing_hosts
    ][: args.max_per_class]
    legitimate_hosts = {hostname(u) for u in legitimate}
    phishing = [
        u for u in phishing if hostname(u) not in legitimate_hosts
    ][: args.max_per_class]

    try:
        tranco_id = fetch_bytes(TRANCO_ID_URL).decode().strip()
    except Exception:
        tranco_id = "unknown"
    print(f"Tranco list ID: {tranco_id}")
    print(f"Phishing URLs (PhishTank): {len(phishing)}")
    print(f"Legitimate URLs (Tranco):  {len(legitimate)}")

    out_path = Path(__file__).resolve().parent.parent / "data" / "phishpro_urls.csv"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["url", "label", "source"])
        for url in phishing:
            writer.writerow([url, 1, "phishpro-urls"])
        for url in legitimate:
            writer.writerow([url, 0, "phishpro-urls"])
    print(f"Wrote {out_path} ({len(phishing) + len(legitimate)} rows)")


if __name__ == "__main__":
    sys.exit(main())
