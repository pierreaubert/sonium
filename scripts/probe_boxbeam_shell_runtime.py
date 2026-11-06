"""Prepare observation-only complete BOXBEAM shell caller/force controls."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from audit_ams_runtime import PIN
from probe_ams_timestep import source_provenance


def prepare(vendor, build, legacy, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    relative = "engine/source/elements/shell/coque/cforc3.F";path = build / relative
    before = path.read_bytes()
    if before != (legacy / "instrumented.F").read_bytes():
        raise ValueError("Existing CFORC observation provenance changed")
    pinned = subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + relative])
    compatibility = source_provenance(pinned, (legacy / "before.F").read_bytes())
    text = before.decode();anchor = "      INTEGER SDIR_A"
    assert text.count(anchor) == 1 and "MINIQA_BBS" not in text
    text = text.replace(anchor, "      INTEGER MINIQA_BBS_U,MINIQA_BBS_I,MINIQA_BBS_N,\n     . MINIQA_BBS_D,MINIQA_BBS_P\n" + anchor)
    guard = "MTN==2.AND.(NCYCLE<=2.OR.NCYCLE==100.OR.\n     . NCYCLE==1000.OR.NCYCLE==4000)"
    def observation(tag, fields):
        opening = "      IF(" + guard + ")THEN\n        OPEN(NEWUNIT=MINIQA_BBS_U,FILE='miniqa_boxbeam_shell.txt',\n     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')\n        DO MINIQA_BBS_I=JFT,JLT\n"
        opening += f"          WRITE(MINIQA_BBS_U,'(*(ES26.17E3,1X))'){tag},\n     . DBLE(NCYCLE),DBLE(NGL(MINIQA_BBS_I)),\n     . DBLE(NFT+MINIQA_BBS_I),\n"
        return opening + "\n".join("     . " + v + ("," if i < len(fields)-1 else "") for i, v in enumerate(fields)) + "\n        ENDDO\n        CLOSE(MINIQA_BBS_U)\n      ENDIF\n"
    fields = ["DBLE(IHBE)", "DBLE(ISMSTR)", "DBLE(ISHFRAM)", "DBLE(NPTTOT)", "DBLE(IPLA)", "DBLE(ITHK)"]
    fields += [f"{n}(MINIQA_BBS_I)" for n in ["DT1C", "THK0", "MSC", "DMELC"]]
    fields += ["(DBLE(ITAB(IXC(1+MINIQA_BBS_N,MINIQA_BBS_I))),MINIQA_BBS_N=1,4)"]
    for vector in ["X", "V", "VR"]:
        fields += [f"(({vector}(3*(IXC(1+MINIQA_BBS_N,MINIQA_BBS_I)-1)+MINIQA_BBS_D),MINIQA_BBS_D=1,3),MINIQA_BBS_N=1,4)"]
    fields += ["(GBUF%HOURG(MINIQA_BBS_I+NEL*(MINIQA_BBS_P-1)),MINIQA_BBS_P=1,5)", "EANI(NFT+NUMELS+MINIQA_BBS_I)"]
    anchor = "        CALL CMAIN3(TIMERS,"
    assert text.count(anchor) == 1;text = text.replace(anchor, observation("ZERO", fields) + anchor)
    fields = [f"{a}{d}(MINIQA_BBS_I)" for a in ["E1", "E2", "E3"] for d in ["X", "Y", "Z"]]
    fields += [f"{n}(MINIQA_BBS_I)" for n in ["PX1", "PX2", "PY1", "PY2", "AREA", "VHX", "VHY", "STI", "STIR", "DMELC"]]
    fields += [f"{a}{d}{n}(MINIQA_BBS_I)" for n in range(1, 5) for a in ["F", "M"] for d in range(1, 4)]
    fields += ["EANI(NFT+NUMELS+MINIQA_BBS_I)"]
    anchor = "     B            E3X    ,E3Y    ,E3Z     ,IHBE    ,NPTTOT ,FZERO  )"
    assert text.count(anchor) == 1;text = text.replace(anchor, anchor + "\n" + observation("ONE", fields))
    (scratch / "cforc3.before.F").write_bytes(before);(scratch / "cforc3.instrumented.F").write_text(text)
    (scratch / "legacy_before.F").write_bytes((legacy / "before.F").read_bytes())
    doc = dict(commit=PIN, full_case_qualified=False, source=relative, compatibility=compatibility,
        legacy_prepare=json.loads((legacy / "prepare.json").read_text()),
        before_sha256=hashlib.sha256(before).hexdigest(), instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),
        scope="Observation-only all original shell corners,global velocities,old hourglass/mass histories,frames,complete nodal forces/moments and new AMS coefficients at six epochs. Existing LAW19 observations retained. No native trajectory qualification.")
    (scratch / "prepare.json").write_text(json.dumps(doc, indent=2) + "\n");path.write_text(text)
    print("Prepared complete original BOXBEAM shell caller/force observations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "build", "legacy", "scratch"]: p.add_argument(name, type=Path)
    a = p.parse_args();prepare(a.vendor, a.build, a.legacy, a.scratch)
