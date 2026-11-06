"""Prepare original BOXBEAM CMAIN3 material-input/state/resultant observations."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from audit_ams_runtime import PIN
from probe_ams_timestep import source_provenance


def prepare(vendor, build, scratch, case="boxbeam"):
    if case not in ("boxbeam", "idel"):
        raise ValueError("Unsupported original material observation case")
    scratch.mkdir(parents=True, exist_ok=False)
    relative = "engine/source/materials/mat_share/cmain3.F"
    path = build / relative; before = path.read_bytes()
    pinned = subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + relative])
    compatibility = source_provenance(pinned, before); text = before.decode()
    anchor = "      EXTERNAL FINTER"
    assert text.count(anchor) == 1 and "MINIQA_BBM" not in text
    text = text.replace(anchor, anchor + "\n      INTEGER MINIQA_BBM_U,MINIQA_BBM_I,MINIQA_BBM_P,MINIQA_BBM_K\n      TYPE(L_BUFEL_), POINTER :: MINIQA_BBM_L\n")
    guard = "MTN==2.AND.(NCYCLE<=2.OR.NCYCLE==100.OR.\n     . NCYCLE==1000.OR.NCYCLE==4000)"
    if case == "idel":
        guard = "MTN==2.AND.(NCYCLE<=2.OR.MOD(NCYCLE,100)==0.OR.\n     . (NCYCLE>=150.AND.NCYCLE<=200))"
    def rows(tag, fields):
        out = f"          WRITE(MINIQA_BBM_U,'(*(ES26.17E3,1X))'){tag},\n     . DBLE(NCYCLE),DBLE(NFT+MINIQA_BBM_I),DBLE(NGL(MINIQA_BBM_I)),\n"
        return out + "\n".join("     . " + f + ("," if i < len(fields)-1 else "") for i, f in enumerate(fields)) + "\n"
    def layer(tag):
        out = "        DO MINIQA_BBM_P=1,NPT\n          MINIQA_BBM_L => ELBUF_STR%BUFLY(1)%LBUF(IR,IS,MINIQA_BBM_P)\n          DO MINIQA_BBM_I=JFT,JLT\n"
        out += rows(tag, ["DBLE(MINIQA_BBM_P)"] + [f"MINIQA_BBM_L%SIG(NEL*{k}+MINIQA_BBM_I)" for k in range(5)] + ["MINIQA_BBM_L%PLA(MINIQA_BBM_I)"])
        return out + "          ENDDO\n        ENDDO\n"
    opening = "      IF(" + guard + ")THEN\n        OPEN(NEWUNIT=MINIQA_BBM_U,FILE='miniqa_idel_plastic.txt',\n     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')\n        DO MINIQA_BBM_I=JFT,JLT\n"
    fields = ["DBLE(IPLA)", "DBLE(ITHK)", "DBLE(JHBE)", "DBLE(ISMSTR)", "DBLE(NPT)", "DBLE(NLAY)",
              "DBLE(IFAILURE)", "DBLE(JTHE)", "DBLE(IEXPAN)", "DM"]
    fields += [f"{n}(MINIQA_BBM_I)" for n in ["DT1C", "AREA", "THK0", "THK", "EXX", "EYY", "EXY", "EXZ", "EYZ", "KXX", "KYY", "KXY", "OFF", "RHO", "SSP", "NU", "SHF", "GS", "G", "A11", "A12", "ALPE"]]
    fields += [f"EINT(MINIQA_BBM_I,{k})" for k in [1, 2]]
    fields += [f"FOR(MINIQA_BBM_I,{k})" for k in range(1, 6)] + [f"MOM(MINIQA_BBM_I,{k})" for k in range(1, 4)]
    entry = opening + rows("ZERO", fields) + rows("FIVE", ["GBUF%WPLA(MINIQA_BBM_I)","DBLE(GBUF%G_WPLA)"]) + "        ENDDO\n" + layer("TWO")
    entry += "        IF(NCYCLE==0)THEN\n          MINIQA_BBM_I=JFT\n" + rows("FOUR", [f"DBLE(MAT_ELEM%MAT_PARAM(MAT(JFT))%IPARAM({k}))" for k in range(1, 5)] + [f"MAT_ELEM%MAT_PARAM(MAT(JFT))%UPARAM({k})" for k in range(1, 11)]) + "        ENDIF\n        CLOSE(MINIQA_BBM_U)\n      ENDIF\n"
    anchor = "      DAMP_BUF => ELBUF_STR%DAMP_RANGE"
    assert text.count(anchor) == 1; text = text.replace(anchor, anchor + "\n" + entry)
    fields = [f"{n}(MINIQA_BBM_I)" for n in ["THK", "SSP", "RHO", "A11", "A12", "G", "GS", "OFF", "SHF"]]
    fields += [f"FOR(MINIQA_BBM_I,{k})" for k in range(1, 6)] + [f"MOM(MINIQA_BBM_I,{k})" for k in range(1, 4)]
    fields += [f"EINT(MINIQA_BBM_I,{k})" for k in [1, 2]]
    exit = opening + rows("ONE", fields) + rows("SIX", ["GBUF%WPLA(MINIQA_BBM_I)","DBLE(GBUF%G_WPLA)"]) + "        ENDDO\n" + layer("THREE")
    exit += "        DO MINIQA_BBM_P=1,NPT\n          DO MINIQA_BBM_I=JFT,JLT\n"
    exit += rows("SEVEN",["DBLE(MINIQA_BBM_P)","THKLY((MINIQA_BBM_P-1)*JLT+MINIQA_BBM_I)","THK0(MINIQA_BBM_I)"])
    exit += "          ENDDO\n        ENDDO\n        CLOSE(MINIQA_BBM_U)\n      ENDIF\n"
    anchor = "      call my_dealloc(MATLY)"
    assert text.count(anchor) == 1; text = text.replace(anchor, exit + anchor)
    (scratch / "cmain3.before.F").write_bytes(before); (scratch / "cmain3.instrumented.F").write_text(text)
    doc = dict(commit=PIN, full_case_qualified=False, case=case, source=relative, compatibility=compatibility,
               before_sha256=hashlib.sha256(before).hexdigest(), instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),
               scope="Observation-only original CMAIN3 inputs,processed flags,all five material-point states,resultants and work at cycles0-2,100,1000,4000. No physical mutation or native trajectory qualification.")
    (scratch / "prepare.json").write_text(json.dumps(doc, indent=2) + "\n");path.write_text(text)
    print("Prepared observation-only BOXBEAM material/resultant records")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "build", "scratch"]: p.add_argument(name, type=Path)
    p.add_argument("--case", choices=["boxbeam", "idel"], default="idel")
    a = p.parse_args();prepare(a.vendor, a.build, a.scratch, a.case)
