"""Extract initial contact searches from the retained original ACTIV starter report."""
import gzip
import hashlib
import json
import re
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5'
raw=gzip.decompress((root/'original_starter_report.txt.gz').read_bytes())
records={}
interface=None
reverse=None
for line in raw.decode().splitlines():
    match=re.match(r'\s*INTERFACE NUMBER\. .*?\s+(\d+)\s*$',line)
    if match:
        interface=int(match[1]);reverse=None
    if interface is not None and re.match(r'\s*(SECONDARY|MAIN)\s+NEAREST\s+NEAREST',line):
        reverse=line.strip().startswith('MAIN')
    if reverse is not None:
        match=re.match(r'^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)(?:\s+[-+0-9.E]+)?\s*$',line)
        if match:
            node,nearest,segment,a,b=map(int,match.groups())
            record=dict(interface=interface,reverse=reverse,node=node,nearest_node=nearest,segment_index=segment-1,endpoints=[a,b])
            key=(interface,reverse,node)
            if key in records:
                assert records[key]==record
            records[key]=record
        elif not line.strip():
            reverse=None
assert len(records)==389,len(records)
(root/'contact_search_reference.json').write_text(json.dumps(dict(verified=False,description='Initial search table extracted from the retained original starter report; not transient parity.',source_sha256=hashlib.sha256(raw).hexdigest(),records=list(records.values())),indent=2)+'\n')
print(f'{len(records)} original initial contact searches retained')
