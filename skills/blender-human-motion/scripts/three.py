"""One offline invocation creates separate, editable .blend files and audits."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import motion
from intent import STUDIES

def run(argv):
    parser=argparse.ArgumentParser(description="白い人形の3演技を別々に保存し、半コマ刻みで検査します")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--actor",choices=("white-male","white-female","both"),default="both")
    args=parser.parse_args(argv)
    output=args.output.resolve()
    actors=("white-male","white-female") if args.actor=="both" else (args.actor,)
    output.mkdir(parents=True,exist_ok=False)
    rules=output/"half-frames.json"
    with rules.open("x",encoding="utf8") as f:f.write('{"half_frames":true}')
    for actor in actors:
        for key,words in STUDIES.items():
            base=output/(actor.removeprefix("white-")+"-"+key)
            clip=str(base.with_suffix(".blend"))
            motion.main(["generate","--actor",actor,"--text",words[0],"--output",clip])
            motion.main(["inspect","--input",clip,"--constraints",str(rules),"--report",str(base.with_suffix(".json"))])

if __name__=="__main__":
    run(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
