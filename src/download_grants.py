from pathlib import Path
import requests

RAW = Path("data/raw/grants")
OSF_NODE = "4d6rx"
FIGSHARE_ARTICLE = 12728087


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print(f"  exists, skipped: {target}")
        return
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(target, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    print(f"  saved: {target} ({target.stat().st_size / 1e6:.1f} MB)")


def osf_walk(url: str, folder: Path) -> None:
    """Walk an OSF storage folder recursively and download every file."""
    while url:
        page = requests.get(url, timeout=60).json()
        for item in page["data"]:
            attr = item["attributes"]
            if attr["kind"] == "folder":
                osf_walk(item["relationships"]["files"]["links"]["related"]["href"],
                         folder / attr["name"])
            else:
                download(item["links"]["download"], folder / attr["name"])
        url = page["links"].get("next")


def main() -> None:
    print("NIH (OSF):")
    osf_walk(f"https://api.osf.io/v2/nodes/{OSF_NODE}/files/osfstorage/", RAW / "nih")

    print("AIBS (figshare):")
    meta = requests.get(f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE}", timeout=60).json()
    print(f"  licence: {meta.get('license', {}).get('name')}")
    for f in meta["files"]:
        download(f["download_url"], RAW / "aibs" / f["name"])


if __name__ == "__main__":
    main()
