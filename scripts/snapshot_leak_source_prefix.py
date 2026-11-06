"""Retain complete prefix epochs from an ongoing source history without stopping it."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess

from decode_oc_staged_time_precision import names
from decode_oc_time_precision import CONVERTER_SHA, sha

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'
ENGINE = '9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df'


def records(data, *, partial=False):
    if len(data) < 4:
        raise ValueError('Source record marker required')
    endian = next((e for e in ['>', '<'] if 0 < struct.unpack_from(e+'I', data)[0] < 1024*1024), None)
    if endian is None:
        raise ValueError('Recognizable source sequential record format required')
    result, position = [], 0
    while position < len(data):
        if position+4 > len(data):
            if partial: break
            raise ValueError('Truncated marker')
        length = struct.unpack_from(endian+'I', data, position)[0]
        end = position+length+8
        if length > 1024*1024:
            raise ValueError('Invalid source record size')
        if end > len(data):
            if partial: break
            raise ValueError('Truncated record')
        if data[position:position+4] != data[end-4:end]:
            raise ValueError('Corrupt source record')
        result.append((position, length, end))
        position = end
    return endian, result


def layout(data, golden):
    endian, parsed = records(data)
    samples = len(golden['time'])
    choices = []
    for width in range(1, 16):
        header = len(parsed)-samples*width
        if not 0 < header < 512:
            continue
        lengths = [record[1] for record in parsed[header:header+width]]
        if lengths[0] not in [4,8]:
            continue
        valid = True
        for i,time in enumerate(golden['time']):
            block = parsed[header+i*width:header+(i+1)*width]
            if [r[1] for r in block] != lengths:
                valid = False; break
            position = block[0][0]+4
            actual = struct.unpack_from(endian+('f' if lengths[0]==4 else 'd'),data,position)[0]
            if float(format(actual,'.6e')) != time:
                valid = False; break
        if valid:
            choices.append((endian, header, width, lengths))
    if len(choices) != 1:
        raise ValueError('One layout verified against every actual completed baseline epoch required')
    return choices[0]


def physical_identity(parent, baseline, job, template_job):
    """Check executed physical decks, allowing only comment changes in includes."""
    roots = [parent/'miniqa'/job['case']/'data',
             baseline/'miniqa'/job['case']/'data']
    hashes = [job['input_sha256'], template_job['executed_input_sha256']]
    proof = {}
    for name in ['RBPLI_0000.rad', 'REFSTA_file', 'qadiags.inc']:
        paths = [root/name for root in roots]
        actual = [sha(path) for path in paths]
        if any(digest != recorded[name] for digest,recorded in zip(actual,hashes)):
            raise ValueError('Executed source physical input changed: '+name)
        contents = [path.read_bytes() for path in paths]
        if name == 'qadiags.inc':
            contents = [b'\n'.join(line.rstrip() for line in text.splitlines()
                                  if line.strip() and not line.lstrip().startswith((b'#', b'Copyright>')))
                        for text in contents]
        if contents[0] != contents[1]:
            raise ValueError('Matching original physical inputs required: '+name)
        proof[name] = dict(parent_sha256=actual[0], baseline_sha256=actual[1],
                           comments_ignored=name == 'qadiags.inc')
    return proof


def snapshot(parent, baseline, output, converter, end):
    if not math.isfinite(end) or end <= 0. or sha(converter) != CONVERTER_SHA:
        raise ValueError('Positive finite prefix and pinned original converter required')
    job_path = parent/'source-job.json'
    job = json.loads(job_path.read_text())
    template_job = json.loads((baseline/'job.json').read_text())
    template_doc = json.loads(next((baseline/'output').rglob('run2_*.json')).read_text())
    if (job['source_revision'] != PIN or job['exe_sha256']['engine_linux64_gf'] != ENGINE
            or job['case'] != template_job['case'] or job['end'] <= end
            or template_job['complete'] is not True or template_job['normal_exit'] != 0
            or template_job['executable_sha256']['engine_linux64_gf'] != ENGINE):
        raise ValueError('Original pinned parent and completed matching physical baseline required')
    identity = physical_identity(parent, baseline, job, template_job)
    source = next((parent/'scratch').rglob('*T01'))
    template = next((baseline/'scratch').rglob('*T01'))
    template_bytes = template.read_bytes()
    endian, header, width, lengths = layout(template_bytes, template_doc)
    # Capture a bounded immutable image. The source writer continues appending
    # to its own file; an unfinished tail is never included in the prefix.
    with source.open('rb') as stream:
        captured = stream.read(source.stat().st_size)
    actual_endian, parsed = records(captured, partial=True)
    if actual_endian != endian or [r[1] for r in parsed[:header]] != [r[1] for r in records(template_bytes)[1][:header]]:
        raise ValueError('Parent source history header structure changed')
    retained, previous = 0, -1.
    for offset in range(header, len(parsed)-width+1, width):
        block = parsed[offset:offset+width]
        if [r[1] for r in block] != lengths:
            raise ValueError('Parent source sample structure changed')
        time = struct.unpack_from(endian+('f' if lengths[0]==4 else 'd'), captured, block[0][0]+4)[0]
        if not math.isfinite(time) or time <= previous:
            raise ValueError('Distinct actual source epochs required')
        previous = time
        retained += 1
        if time >= end:
            boundary = block[-1][2]
            break
    else:
        raise ValueError('Parent has not yet recorded the requested prefix endpoint')
    output.mkdir(exist_ok=False, parents=True)
    (output/'captured-parent.bin').write_bytes(captured)
    local = output/source.name
    local.write_bytes(captured[:boundary])
    for title in source.parent.glob('*_TITLES'):
        shutil.copy2(title, output/title.name)
    result = subprocess.run([str(converter.resolve()), local.name], cwd=output,
                            capture_output=True,text=True,check=True)
    (output/'converter.log').write_text(result.stdout+result.stderr)
    with local.with_name(local.name+'.csv').open() as stream:
        reader = csv.reader(stream)
        header_cells = next(reader)
        keep = [i for i,cell in enumerate(header_cells)
                if i == 0 or re.sub(r' var [0-9]+$', '', ' '.join(cell.split())).lower() != '(null)']
        columns = names([header_cells[i] for i in keep])
        data = [[float(row[i]) for i in keep] for row in reader]
    if len(data) != retained or set(columns) != set(template_doc['channels']):
        raise ValueError('Every original prefix channel and epoch must be retained')
    times = [row[0] for row in data]
    if times[0] != 0. or times[-1] < end-1e-8 or any(b<=a for a,b in zip(times,times[1:])):
        raise ValueError('Complete distinct prefix observation coverage required')
    doc = dict(case=job['case'],time=times,channels={name:{'values':[row[i+1] for row in data]}
               for i,name in enumerate(columns)},meta=dict(engine_commit=PIN,normal_termination=False,
               prefix_observed_through=previous,decimation=None,threads=1,np=1,
               scope='Recorded prefix from an ongoing original full source run; parent normal termination is not claimed.'))
    (output/'reference.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    proof = dict(case=job['case'],requested_end=end,observed_end=previous,samples=retained,
                 header_records=header,sample_record_lengths=lengths,retained_bytes=boundary,
                 captured_parent_sha256=sha(output/'captured-parent.bin'),prefix_history_sha256=sha(local),
                 template_raw_sha256=sha(template),template_reference_sha256=sha(next((baseline/'output').rglob('run2_*.json'))),
                 parent_job=job,parent_job_sha256=sha(job_path),converter_sha256=sha(converter),
                 physical_input_identity=identity,
                 reference_sha256=sha(output/'reference.json'),parent_full_case_completion_claimed=False,
                 full_case_qualified=False,physical_work_certified=False,
                 scope='Unmodified complete raw prefix frames through the requested endpoint. '
                       'Frame layout checked against every epoch of a completed matching original source baseline. '
                       'The running parent is neither stopped nor marked complete; prefix evidence only.')
    (output/'snapshot.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['parent','baseline','output','converter']:
        parser.add_argument(name,type=Path)
    parser.add_argument('--end',type=float,default=.1)
    args=parser.parse_args()
    result=snapshot(args.parent,args.baseline,args.output,args.converter,args.end)
    print(result['samples'],'actual prefix observations; parent remains unchanged')
