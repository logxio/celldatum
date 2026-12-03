"""Run both Table S6 aggregators after every required job has completed."""
from pathlib import Path
import runpy
from common import OUT

HERE = Path(__file__).resolve().parent
REQUIRED = [
    f'p1_runtime_{dataset}_{method}.json'
    for dataset in ('adamson', 'sciplex')
    for method in ('scgen', 'pca_cfm', 'latent_ddpm')
] + ['p2a_runtime.json', 'p2b_runtime.json', 'p3_runtime.json']


def main():
    missing = [str(OUT / name) for name in REQUIRED if not (OUT / name).is_file()]
    if missing:
        raise SystemExit('Table S6 jobs are incomplete; missing files:\n' + '\n'.join(missing))
    runpy.run_path(str(HERE / 'aggregate_p1.py'), run_name='__main__')
    runpy.run_path(str(HERE / 'aggregate_p23.py'), run_name='__main__')
    (OUT / 'finalized.flag').write_text('aggregators complete\n')
    print('FINALIZED')


if __name__ == '__main__':
    main()
