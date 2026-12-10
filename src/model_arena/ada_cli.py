"""Explicit command-line entry point for the two ADA protocols."""
import argparse,json
from pathlib import Path
from .ada import ADADataset,ADARun
from .ada_config import ADAConfig


def main():
    parser=argparse.ArgumentParser(description='ADA real · X3 · DLinear/TiDE/TFT-GRU')
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--mode',choices=['fixed','hpo'],required=True)
    parser.add_argument('--workspace',type=Path,default=Path.cwd())
    parser.add_argument('--stage',choices=['plan','all','prepare','fit','predict','postprocess','publish','fast','progress'],default='all')
    args=parser.parse_args();common=json.loads(args.config.read_text(encoding='utf-8'))
    cfg=ADAConfig(source=common['source'],publication=common.get('publication',{}),mode=args.mode,**common.get('training',{}))
    if args.stage=='plan':print(json.dumps(cfg.plan(),indent=2,ensure_ascii=False));return
    base=args.workspace.resolve()
    calendar=Path(common['calendar_path']);calendar=calendar if calendar.is_absolute() else base/calendar
    dataset=ADADataset.create(base/common.get('dataset_dir','datasets/ada_real'),source=cfg.source,calendar_path=calendar)
    run=ADARun.create(base/'runs'/('ada_'+args.mode),config=cfg,dataset=dataset)
    if args.stage=='all':run.run_all()
    elif args.stage=='fast':run.show_fast()
    elif args.stage=='progress':run.show_progress()
    else:getattr(run,args.stage)()
    print(json.dumps(run.status(),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
