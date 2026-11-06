"""Recover binary-history timestamps while preserving every legacy channel value."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

CONVERTER_SHA='704d647331ae4befd329d18b991d644f2af930abd117c5d204c23925f75fc8db'
# The retained converter calls fprintf(stream,"%e",value). Only formatting is
# interposed: the same original binary still reads the unchanged T01 data.
SHIM='''#include <stdio.h>
#include <stdarg.h>
#include <string.h>
int fprintf(FILE *stream, const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    int result = vfprintf(stream, strcmp(format, "%e") == 0 ? "%.17e" : format, arguments);
    va_end(arguments);
    return result;
}
'''


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def verify(legacy,precise,expected_times):
    times=[];count=0
    with legacy.open(newline='') as old,precise.open(newline='') as new:
        a,b=csv.reader(old),csv.reader(new)
        if next(a)!=next(b):raise ValueError('Decoder changed the original channel headers')
        for i,(before,after) in enumerate(zip(a,b,strict=True)):
            if i>=len(expected_times) or len(before)!=len(after) or float(before[0])!=expected_times[i]:
                raise ValueError('Decoder row identity changed')
            for x,y in zip(before,after,strict=True):
                value=float(y)
                if not math.isfinite(value) or float(format(value,'.6e'))!=float(x):
                    raise ValueError('Higher precision does not reproduce a legacy numeric value')
                count+=1
            time=float(after[0])
            if times and time<=times[-1]:
                raise ValueError('Binary timestamps are not distinct; do not invent or jitter epochs')
            times.append(time)
    if len(times)!=len(expected_times):raise ValueError('Incomplete precision decode')
    return times,count


def verified_reference(root, original_json, history, converter):
    """Recheck cached precision output against the raw history and actual CSV."""
    proof = json.loads((root/'decode.json').read_text())
    paths = {'raw_history_sha256': history,
             'legacy_csv_sha256': history.with_name(history.name+'.csv'),
             'precise_csv_sha256': root/'work'/(history.name+'.csv'),
             'converter_sha256': converter,
             'format_shim_source_sha256': root/'format_precision.c',
             'format_shim_library_sha256': root/'format_precision.so',
             'legacy_json_sha256': original_json}
    if (sha(converter) != CONVERTER_SHA or proof.get('converter_sha256') != CONVERTER_SHA
            or any(proof.get(k) != sha(path) for k, path in paths.items())
            or sha(root/'work'/history.name) != sha(history)
            or (root/'format_precision.c').read_text() != SHIM):
        raise ValueError('Timestamp precision decoder provenance changed')
    legacy = json.loads(original_json.read_text())
    times, count = verify(paths['legacy_csv_sha256'], paths['precise_csv_sha256'], legacy['time'])
    if (proof.get('legacy_numeric_values_reproduced') != count
            or proof.get('samples') != len(times)
            or any(proof.get(k) is not True for k in ['channel_values_unchanged',
                    'legacy_timestamp_roundtrip', 'strictly_increasing_binary_times'])):
        raise ValueError('Incomplete timestamp precision evidence')
    legacy['time'] = times
    legacy['meta']['timestamp_precision_decode'] = proof
    data = json.loads((root/'reference.json').read_text())
    if data != legacy:
        raise ValueError('Precision reference changed original data or actual binary timestamps')
    return data


def decode(history,legacy_csv,original_json,converter,root):
    if sha(converter)!=CONVERTER_SHA:raise ValueError('Pinned original converter required')
    root.mkdir(parents=True,exist_ok=False);work=root/'work';work.mkdir()
    source=root/'format_precision.c';source.write_text(SHIM);library=root/'format_precision.so'
    subprocess.run(['cc','-O2','-Wall','-Wextra','-Werror','-fPIC','-shared',str(source),'-o',str(library)],check=True)
    raw_sha=sha(history);local=work/history.name;shutil.copy2(history,local)
    for title in history.parent.glob('*_TITLES'):shutil.copy2(title,work/title.name)
    env=os.environ.copy();env['LC_ALL']='C'
    env['LD_PRELOAD']=str(library.resolve())+(':'+env['LD_PRELOAD'] if env.get('LD_PRELOAD') else '')
    result=subprocess.run([str(converter.resolve()),local.name],cwd=work,env=env,check=True,capture_output=True,text=True)
    (root/'converter.log').write_text(result.stdout+result.stderr)
    precise=local.with_name(local.name+'.csv')
    data=json.loads(original_json.read_text());times,count=verify(legacy_csv,precise,data['time'])
    if sha(history)!=raw_sha or sha(local)!=raw_sha:raise ValueError('Raw binary history changed during decode')
    proof=dict(raw_history_sha256=raw_sha,legacy_csv_sha256=sha(legacy_csv),precise_csv_sha256=sha(precise),
        converter_sha256=CONVERTER_SHA,format_shim_source_sha256=sha(source),format_shim_library_sha256=sha(library),
        legacy_json_sha256=sha(original_json),legacy_numeric_values_reproduced=count,samples=len(times),
        channel_values_unchanged=True,legacy_timestamp_roundtrip=True,strictly_increasing_binary_times=True,
        scope='Original converter and binary input unchanged; only decimal formatting raised from7 to18 significant digits. Every original printed numeric value roundtrips exactly. Only timestamps replace the legacy JSON fields; all channel values retained unchanged.')
    data['time']=times;data['meta']['timestamp_precision_decode']=proof
    output=root/'reference.json';output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    (root/'decode.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['history','legacy_csv','original_json','converter','root']:p.add_argument(n,type=Path)
    a=p.parse_args();d=decode(a.history,a.legacy_csv,a.original_json,a.converter,a.root)
    print(d['samples'],'strict binary timestamps;',d['legacy_numeric_values_reproduced'],'legacy values preserved')
