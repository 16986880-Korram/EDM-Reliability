EA EDM Official Data Downloader

Purpose:
Downloads the 8 official Environment Agency files required by the EDM-Reliability research project:
- 2024 and 2025 detailed EDM Start/Stop archives
- 2020 to 2025 annual EDM return archives

Recommended execution:
1. Unzip this downloader bundle on your Mac.
2. Open Terminal in this folder.
3. Run: python3 -m pip install requests
4. Run: python3 download_all_edm.py

If all 8 files validate successfully, the script creates:
EA_EDM_Official_2020_2025_Bundle.zip

That resulting ZIP contains all 8 original official ZIP files plus checksums_and_manifest.csv.

Why local/Mac is recommended:
Google Colab has already shown that the Environment Agency binary endpoint can reject or fail cloud-runtime transfers. A normal UK/local browser/network is more likely to work.

Do not rename or edit the downloaded raw ZIP files before project ingestion.
