"""Observe BOXBEAM rotational AMS, constrained solve, and velocity updates."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from audit_ams_runtime import PIN
from probe_ams_timestep import source_provenance


def prepare(vendor, build, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    paths = ["engine/source/time_step/dtnodams.F", "engine/source/ams/sms_mass_scale_2.F", "engine/source/assembly/velocity.F"]
    before = {};compatibility = {}
    for relative in paths:
        before[relative] = (build / relative).read_bytes()
        pinned = subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + relative])
        compatibility[relative] = source_provenance(pinned, before[relative])
        (scratch / (Path(relative).stem + ".before.F")).write_bytes(before[relative])
    guard = "NUMNOD==979.AND.NSPMD==1.AND.(NCYCLE<=3.OR.\n     . NCYCLE==100.OR.NCYCLE==1000.OR.NCYCLE==4000)"
    def observe(tag, fields, header=None, owner=None, velocity_phase=False):
        # RESOL increments NCYCLE before VELOCITY. Associate its observations
        # with the force/solve epoch that generated this velocity update.
        cycle = "NCYCLE-1" if velocity_phase else "NCYCLE"
        condition = guard.replace("NCYCLE", "("+cycle+")") + (".AND." + owner if owner else "")
        text = "      IF(" + condition + ")THEN\n        OPEN(NEWUNIT=MINIQA_BBM_U,FILE='miniqa_boxbeam_motion.txt',\n     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')\n"
        if header:
            text += "        WRITE(MINIQA_BBM_U,'(*(ES26.17E3,1X))')\n"
            text += "\n".join("     . " + value + ("," if i < len(header)-1 else "") for i,value in enumerate(header)) + "\n"
        text += "        DO MINIQA_BBM_I=1,NUMNOD\n          WRITE(MINIQA_BBM_U,'(*(ES26.17E3,1X))')" + str(tag) + ",\n     . DBLE("+cycle+"),DBLE(ITAB(MINIQA_BBM_I)),\n"
        text += "\n".join("     . " + value + ("," if i < len(fields)-1 else "") for i,value in enumerate(fields))
        return text + "\n        ENDDO\n        CLOSE(MINIQA_BBM_U)\n      ENDIF\n"
    docs = {}
    for relative in paths:
        text = before[relative].decode();assert "MINIQA_BBM" not in text
        if relative == paths[0]:
            anchor = "      INTEGER N, NN, K1, KMAX1, K2, KMAX2, ISTOP,I,"
            assert text.count(anchor) == 1;text = text.replace(anchor, "      INTEGER MINIQA_BBM_U,MINIQA_BBM_I\n" + anchor)
            fields = ["DBLE(NODNX_SMS(MINIQA_BBM_I))"] + [f"{v}(MINIQA_BBM_I)" for v in ["IN", "STIFN", "STIFR", "ADI"]]
            header = ["6D0", "DBLE(NCYCLE)", "TT", "DT1", "DT2", "DT12", "DTMINS", "DTFACS", "DBLE(IRODDL)", "DBLE(NODADT)", "DBLE(ANIM_N(12))", "DBLE(OUTP_N(3))", "DBLE(H3D_DATA%N_SCAL_DINER)"]
            anchor = '      call my_alloc(TAG, NUMNOD, "TAG")';assert text.count(anchor) == 1
            text = text.replace(anchor, observe("4D0",fields,header) + anchor)
            anchor = "      call my_dealloc(TAG)";assert text.count(anchor) == 1
            text = text.replace(anchor, observe("5D0",fields) + anchor)
        elif relative == paths[1]:
            anchor = "      INTEGER I, N, ISP, IT, IX, IERROR";assert text.count(anchor) == 1
            text = text.replace(anchor, "      INTEGER MINIQA_BBM_U,MINIQA_BBM_I\n" + anchor)
            fields = [f"{v}(MINIQA_BBM_I)" for v in ["MS", "IN"]]
            fields += [f"DBLE({v}(MINIQA_BBM_I))" for v in ["ICODT", "ICODR", "ISKEW", "NODXI_SMS"]]
            fields += [f"{v}({i},MINIQA_BBM_I)" for v in ["X", "D", "V", "VR", "A", "AM"] for i in [1, 2, 3]]
            header = ["-1D0", "DBLE(NCYCLE)", "TT", "DT1", "DT2", "DT12", "TOL_SMS", "DBLE(NINDX1_SMS)", "DBLE(NINDX2_SMS)", "DBLE(IDTMINS)", "DBLE(IDTMINS_INT)", "DBLE(NRBODY)", "DBLE(NJOINT)", "DBLE(NFXVEL)"]
            anchor = '      call my_alloc(MVSKW, 3, NUMNOD, "MVSKW")';assert text.count(anchor) == 1
            text = text.replace(anchor, observe("0D0",fields,header,"ITASK==0") + anchor)
            anchor = "      RETURN\n      END";assert text.count(anchor) == 1
            text = text.replace(anchor, observe("1D0",fields,owner="ITASK==0") + anchor)
        else:
            anchor = "      INTEGER  I,N";assert text.count(anchor) == 1
            text = text.replace(anchor, "      INTEGER MINIQA_BBM_U,MINIQA_BBM_I\n" + anchor)
            fields = [f"{v}({i},MINIQA_BBM_I)" for v in ["A", "AR", "V", "VR"] for i in [1, 2, 3]]
            # This caller is in an OpenMP parallel region; single-thread capture
            # is required and the observation guard also verifies NSPMD one.
            anchor = "!$OMP DO SCHEDULE(guided)";location = text.index(anchor)
            text = text[:location] + observe("2D0",fields,velocity_phase=True) + text[location:]
            anchor = "      RETURN\n      END";assert text.count(anchor) == 1
            text = text.replace(anchor, observe("3D0",fields,velocity_phase=True) + anchor)
        (scratch / (Path(relative).stem + ".instrumented.F")).write_text(text)
        docs[relative] = dict(compatibility=compatibility[relative],before_sha256=hashlib.sha256(before[relative]).hexdigest(),instrumented_sha256=hashlib.sha256(text.encode()).hexdigest())
    # All preconditions and anchors are checked before mutating the build tree.
    for relative in paths: (build / relative).write_bytes((scratch / (Path(relative).stem + ".instrumented.F")).read_bytes())
    doc = dict(commit=PIN,full_case_qualified=False,files=docs,scope="Single-thread observation-only before/after rotational AMS and constrained mass solve,and before/after velocity update for all979 physical nodes at cycles0-3,100,1000,4000. No physical-variable mutation or native trajectory qualification.")
    (scratch / "prepare.json").write_text(json.dumps(doc,indent=2) + "\n");print("Prepared original BOXBEAM inertia/acceleration/motion observations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ["vendor", "build", "scratch"]:p.add_argument(n,type=Path)
    a = p.parse_args();prepare(a.vendor,a.build,a.scratch)
