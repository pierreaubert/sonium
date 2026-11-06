"""Observe processed TYPE7 topology, initial gaps, and force/history evolution."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from probe_opencourant_qbat_velocity import constant_provenance

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'


def prepare(vendor, build, scratch):
    outputs = {}
    metadata = {}
    guard = ('NUMNOD==786.AND.NOINT==5.AND.\n'
             '     . (NCYCLE<=2.OR.NCYCLE==100.OR.NCYCLE==1000.OR.\n'
             '     . NCYCLE==4000.OR.NCYCLE==10000.OR.NCYCLE==30000.OR.\n'
             '     . NCYCLE==49000)')

    def capture(tag, fields, loop='JLT', extra=''):
        values = [str(tag)+'D0', 'DBLE(NCYCLE)', 'DBLE(NOINT)', 'TT']+fields
        block = ('      IF('+guard+extra+')THEN\n'
                 '        OPEN(NEWUNIT=MINIQA_A7_U,\n'
                 "     . FILE='miniqa_auto_contact.txt',STATUS='UNKNOWN',\n"
                 "     . POSITION='APPEND',ACTION='WRITE')\n")
        if loop:
            block += '        DO MINIQA_A7_I=1,'+loop+'\n'
            if loop == 'NSN':
                block += '          IF(INTBUF_TAB%NSV(MINIQA_A7_I)==0)CYCLE\n'
        block += "          WRITE(MINIQA_A7_U,'(*(ES26.17E3,1X))')\n"
        block += '\n'.join('     . '+v+(',' if i<len(values)-1 else '') for i,v in enumerate(values))+'\n'
        if loop:
            block += '        ENDDO\n'
        return block+'        CLOSE(MINIQA_A7_U)\n      ENDIF\n'

    for stem in ['i7mainf', 'i7for3']:
        relative = 'engine/source/interfaces/int07/'+stem+'.F'
        path = build/relative
        before = path.read_bytes()
        pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', PIN+':'+relative])
        provenance = constant_provenance(pinned, before)
        text = before.decode()
        assert 'MINIQA_A7' not in text
        anchor = '      INTEGER :: NSN, NTY, NOINT' if stem == 'i7mainf' else '      INTEGER NELTST,ITYPTST,JLT,'
        assert text.count(anchor) == 1
        text = text.replace(anchor, '      INTEGER MINIQA_A7_U, MINIQA_A7_I\n'+anchor)
        if stem == 'i7mainf':
            fields = [f'DBLE({v})' for v in ['NSN','NRTM','IGAP','INACTI','IGSTI','ITIED','MFROT','IFQ','IVIS2','IFORM','IFRIC']]
            fields += ['GAP','GAPMIN','GAPMAX','VISC','VISCF','FRIC','STIGLO','KMIN','KMAX','RSTIF','DTMINI']
            block = capture(0, fields, loop=None, extra='.AND.NCYCLE==0')
            fields = ['DBLE(MINIQA_A7_I)', 'DBLE(INTBUF_TAB%NSV(MINIQA_A7_I))',
                      'DBLE(ITAB(ABS(INTBUF_TAB%NSV(MINIQA_A7_I))))',
                      'INTBUF_TAB%STFNS(MINIQA_A7_I)', 'INTBUF_TAB%GAP_S(MINIQA_A7_I)']
            block += capture(1, fields, loop='NSN', extra='.AND.NCYCLE==0')
            # INTBUF stores the callee's IRECT(4,*) as a flat pointer.
            fields = ['DBLE(MINIQA_A7_I)']+[f'DBLE(ITAB(INTBUF_TAB%IRECTM(4*(MINIQA_A7_I-1)+{i})))' for i in range(1,5)]
            fields += ['INTBUF_TAB%STFM(MINIQA_A7_I)', 'INTBUF_TAB%GAP_M(MINIQA_A7_I)']
            block += capture(2, fields, loop='NRTM', extra='.AND.NCYCLE==0')
            anchor = '      NINLOADP = IPARI(95,NIN)'
            assert text.count(anchor) == 1
            text = text.replace(anchor, block+anchor)
            recorded = dict(topology_fields=fields)
        else:
            ids = ['NSVG(MINIQA_A7_I)']+[f'IX{i}(MINIQA_A7_I)' for i in range(1,5)]
            header = [f'DBLE(ITAB(ABS({v})))' for v in ids]
            fields = header+[f'{a}({d},{n})' for n in ids for a in ['X','V'] for d in range(1,4)]
            fields += ['MS(ABS(NSVG(MINIQA_A7_I)))','DT1','DT2','DT12','DT2T']
            fields += [f'DBLE({v})' for v in ['INACTI','IVIS2','IFRIC','MFROT','IFORM','ITIED','IFQ']]
            fields += ['VISC','VISCF','FRIC']
            fields += [f'{v}(MINIQA_A7_I)' for v in ['GAPV','PENE','STIF','H1','H2','H3','H4','N1','N2','N3']]
            fields += ['CAND_P(INDEX(MINIQA_A7_I))']
            anchor = '      IF(INACTI==5)THEN'
            assert text.count(anchor) == 1
            text = text.replace(anchor, capture(3, fields)+anchor)
            result = header+[f'{prefix}{node}(MINIQA_A7_I)' for node in ['I','1','2','3','4'] for prefix in ['FX','FY','FZ']]
            result += [f'{v}(MINIQA_A7_I)' for v in ['GAPV','PENE','STIF','H1','H2','H3','H4','N1','N2','N3','FNI','KT','C','CF']]
            result += ['CAND_P(INDEX(MINIQA_A7_I))']
            anchor = '      RETURN\n      END'
            assert text.count(anchor) == 1
            text = text.replace(anchor, capture(4, result)+anchor)
            recorded = dict(input_fields=fields, output_fields=result)
        outputs[relative] = before, text.encode()
        metadata[relative] = dict(compatibility=provenance, before_sha256=hashlib.sha256(before).hexdigest(),
                                  instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(), **recorded)
    scratch.mkdir(parents=True, exist_ok=False)
    for relative, (before, after) in outputs.items():
        name = Path(relative).stem
        (scratch/(name+'.before.F')).write_bytes(before)
        (scratch/(name+'.instrumented.F')).write_bytes(after)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=PIN, files=metadata, full_case_qualified=False,
        physical_work_certified=False, scope='Observation-only actual TYPE7 processed topology, initial gaps and candidate force/penetration histories. No physical mutation.'), indent=2)+'\n')
    for relative, (_, after) in outputs.items():
        (build/relative).write_bytes(after)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build','scratch']:
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    prepare(a.vendor, a.build, a.scratch)
