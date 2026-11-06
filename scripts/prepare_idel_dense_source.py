"""Prepare both admitted IDEL refinements with output at every force epoch."""
import argparse
import copy
import json
from pathlib import Path
import shutil
from diagnose_idel_histories import CASE, STARTER, EXE, sha
from retain_idel_source_refinement import engine


def cadence(text,interval):
    lines=text.splitlines(keepends=True);active=False;changed=0
    for i,line in enumerate(lines):
        if line.strip()=='/TFILE/4':active=True;continue
        if active and line.strip() and not line.lstrip().startswith(('#','$')):
            if line.lstrip().startswith('/'):raise ValueError('Missing original output interval')
            lines[i]=f'{interval:.17g}\n';changed+=1;active=False
    if changed!=1:raise ValueError('Exactly one original TFILE card required')
    return ''.join(lines)


def prepare(root,previous,executable_root,interval=1e-12):
    prior=json.loads(previous.read_text())
    if prior.get('case')!=CASE or prior.get('source_convergence_passed_histories')!=70:
        raise ValueError('Complete admitted source pair required')
    root.mkdir(parents=True,exist_ok=False)
    executables=root/'exec';executables.mkdir()
    expected=dict(engine_linux64_gf=EXE,
        starter_linux64_gf='122c09311ecf6155fb998cd980d4c478c01734fdd1d4287e6f7a817b62e39db8',
        th_to_csv_linux64_gf='704d647331ae4befd329d18b991d644f2af930abd117c5d204c23925f75fc8db')
    for name,digest in expected.items():
        if sha(executable_root/name)!=digest:raise ValueError('Unpinned original executable')
        shutil.copy2(executable_root/name,executables/name)
    jobs=[]
    for level,old in zip(['coarse','fine'],prior['jobs'],strict=True):
        if old.get('complete') is not True or old.get('normal_exit')!=0:
            raise ValueError('Unfinished baseline source level')
        if sha(Path(old['reference_artifact']))!=old['reference_artifact_sha256']:
            raise ValueError('Admitted baseline reference changed')
        run=root/level;run.mkdir();miniqa=run/'miniqa'
        shutil.copytree(Path(old['root'])/'miniqa',miniqa)
        case=miniqa/CASE/'data'
        path=case/'IDEL8_0001.rad';path.write_text(cadence(path.read_text(),interval))
        original=Path('crates/sonium-qa/decks/idel_original/IDEL8_0001.rad').read_text()
        engine(original,path.read_text(),old['refinement'],output_interval=interval)
        if sha(case/'IDEL8_0000.rad')!=STARTER:raise ValueError('Original physical starter changed')
        job=copy.deepcopy(old)
        for key in ['normal_exit','session','reference_artifact','reference_artifact_sha256','samples',
                    'minimum_executed_dt','maximum_executed_dt','maximum_added_mass','audited_input_sha256','source_meta']:
            job.pop(key,None)
        job.update(root=str(run.resolve()),level=level,complete=False,output_interval=interval,
            input_sha256={name:sha(case/name) for name in old['input_sha256']},
            executable_root=str(executables.resolve()),executable_sha256=expected,
            baseline_reference=old['reference_artifact'],baseline_reference_sha256=old['reference_artifact_sha256'],
            output_cadence_only_change=True,
            scope='Both admitted original-physical source refinements; only TFILE output interval reduced to1e-12. All factors,CST/DEL controls,physical cards,END0.05 and executables unchanged. No gate tolerance or case qualification changed.')
        (run/'job.json').write_text(json.dumps(job,indent=2)+'\n');jobs.append(job)
    (root/'jobs.json').write_text(json.dumps(dict(case=CASE,full_case_qualified=False,
        physical_work_certified=False,previous=str(previous),output_interval=interval,jobs=jobs),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['root','previous','executable_root']:p.add_argument(n,type=Path)
    a=p.parse_args();prepare(a.root,a.previous,a.executable_root)
