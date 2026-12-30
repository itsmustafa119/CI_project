"""Entry point. Default verifies reference results; --train runs fresh on CPU."""
import argparse
import os
import subprocess
import sys
from src.paths import ROOT, LOGS, TRAINING, TEST_RESULTS, CALIBRATION, ensure_dirs

def run(module,*args,log=None):
    command=[sys.executable,'-u','-m',module,*args]
    if log is None:
        subprocess.run(command,cwd=ROOT,check=True)
    else:
        with (LOGS/log).open('w',encoding='utf8') as out, subprocess.Popen(
                command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,encoding='utf8',errors='replace') as proc:
            for line in proc.stdout:
                print(line,end='',flush=True)
                out.write(line)
            if proc.wait():
                raise RuntimeError(f'Failed: {module}; see logs/{log}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',action='store_true',
                   help='Fresh training and test run; use a separate copy.')
    args=p.parse_args()
    os.environ.update(CI_DEVICE='cpu',MPLBACKEND='Agg',PYTHONIOENCODING='utf-8')
    ensure_dirs()
    run('src.data_setup',log='dataset_setup.log')
    if args.train:
        for path in (TEST_RESULTS/'testResults.npz',TEST_RESULTS/'test_predictions.csv',
                     CALIBRATION/'frozen_model.json',CALIBRATION/'threshold.npy'):
            path.unlink(missing_ok=True)
        for k in ('32','8'):
            run('src.fit',k,log=f'train{k}.log')
        (TRAINING/'device.txt').write_text('cpu')
        run('src.evaluation',log='calibration.log')
        run('src.test',log='test.log')
    run('tests.validate',log='validation.log')
    for module in ('src.question1','src.question2','src.question3','src.question4','src.diagnostics'):
        run(module)
    run('tests.verify_outputs',log='output_verification.log')
    print('All required question outputs generated from the cached test run.')

if __name__=='__main__':
    main()
