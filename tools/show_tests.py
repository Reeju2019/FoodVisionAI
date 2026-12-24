"""Print a short summary of Gradle test results: python tools/show_tests.py [folder] [-v]"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

args = [a for a in sys.argv[1:] if a != "-v"]
root = Path(args[0] if args else "android/app/build/test-results")
for file in sorted(root.rglob("TEST-*.xml")):
    suite = ET.parse(file).getroot()
    print(suite.get("name"), {k: suite.get(k) for k in ("tests", "failures", "errors", "skipped")})
    for case in suite.iter("testcase"):
        for bad in case.findall("failure") + case.findall("error"):
            print("  FAILED", case.get("name"), "-", (bad.get("message") or bad.text or "")[:400])
    if "-v" in sys.argv:
        print(suite.findtext("system-out") or "")
