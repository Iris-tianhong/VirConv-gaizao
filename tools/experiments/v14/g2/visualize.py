"""Plot matched G2-A point errors and far-range height profiles."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exports',type=Path,required=True)
    args=parser.parse_args()
    root=args.exports
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    baseline=json.loads((root/'baselines.json').read_text())
    with (root/'frames.csv').open() as stream:
        rows=[r for r in csv.DictReader(stream) if r['method']=='ggah' and r['distance']=='50']
    if not rows:
        raise ValueError('No far-range reachable labels')
    ordered=sorted(rows,key=lambda r:float(r['mae']))
    # Show typical and worst cases; filenames and selection are recorded in HTML.
    selected=ordered[-4:]+ordered[max(0,len(ordered)//2-2):len(ordered)//2+2]
    plots=root/'plots'
    plots.mkdir(exist_ok=True)
    html=['<meta charset="utf-8"><title>G2-A</title><h1>G2-A matched reachable labels</h1>',
          '<p>Selection: four worst and four median far-MAE frames. Bias = prediction minus observation. All heights in raw LiDAR meters.</p>']
    for row in {r['frame']:r for r in selected}.values():
        fid=row['frame']
        with np.load(str(root/'frames'/(fid+'.npz'))) as z:
            xyz=z['xyz'][z['reachable']]
            prediction=z['prediction'][z['reachable']]
        estimates=[np.full(len(xyz),baseline['median_z']),
                   np.column_stack((xyz[:,:2],np.ones(len(xyz))))@baseline['plane'],prediction]
        fig, axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
        for col,(name,pred) in enumerate(zip(['Train median','Train global plane','GGAH'],estimates)):
            scatter=axes[0,col].scatter(xyz[:,0],xyz[:,1],c=pred-xyz[:,2],s=2,cmap='coolwarm',vmin=-1,vmax=1)
            axes[0,col].set(title=name,xlabel='X (m)',ylabel='Y (m)',xlim=(0,70.4))
            axes[0,col].axvline(50,color='black',lw=.7)
            far=xyz[:,0]>=50
            axes[1,col].scatter(xyz[far,0],xyz[far,2],s=8,label='Observed')
            axes[1,col].scatter(xyz[far,0],pred[far],s=8,label='Predicted')
            axes[1,col].set(xlabel='X (m)',ylabel='Z (m)',xlim=(50,70.4))
            axes[1,col].legend()
        fig.colorbar(scatter,ax=list(axes[0]),label='Signed error (m); colors clipped at +/- 1 m')
        fig.suptitle('Frame '+fid+' | far reachable labels '+row['n']+' | GGAH MAE '+row['mae'])
        fig.savefig(str(plots/(fid+'.png')),dpi=130)
        plt.close(fig)
        html.append('<figure><img style="max-width:100%" src="plots/'+fid+'.png"><figcaption>'+fid+'</figcaption></figure>')
    (root/'index.html').write_text('\n'.join(html),encoding='utf8')


if __name__=='__main__':
    main()
