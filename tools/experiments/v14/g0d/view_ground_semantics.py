"""Interactive 2D/3D ground-label semantic audit. Click a projected point for details."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--frame',default='001765')
    args=parser.parse_args()
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button,CheckButtons
    from PIL import Image
    classes=json.loads((args.root/'metadata.json').read_text())['classes']
    ids=[r['frame'] for r in json.loads((args.root/'selection.json').read_text())]
    state={'index':ids.index(args.frame) if args.frame in ids else 0,'far':True}
    fig=plt.figure(figsize=(15,8))
    image_ax=fig.add_subplot(221)
    heat_ax=fig.add_subplot(223)
    space_ax=fig.add_subplot(122,projection='3d')
    fig.subplots_adjust(bottom=.13)
    prev=Button(fig.add_axes([.02,.02,.08,.045]),'Previous')
    next_button=Button(fig.add_axes([.11,.02,.08,.045]),'Next')
    toggle=CheckButtons(fig.add_axes([.21,.015,.14,.06]),['X >= 50 m'],[True])
    detail=fig.text(.37,.025,'Click a point in the RGB view',fontsize=9)
    def render():
        fid=ids[state['index']]
        directory=args.root/'frames'/fid
        with np.load(directory/'audit.npz') as data:
            state['data']={k:data[k] for k in data.files}
        data=state['data']
        mask=data['xyz'][:,0]>=50 if state['far'] else np.ones(len(data['xyz']),bool)
        mask &= data['projection_valid']
        indices=np.flatnonzero(mask)
        state['indices']=indices
        road=data['probabilities'][indices,0].astype(float)
        image_ax.clear();heat_ax.clear();space_ax.clear()
        rgb=np.asarray(Image.open(directory/'image.png'))
        image_ax.imshow(rgb)
        state['scatter']=image_ax.scatter(*data['uv'][indices].T,c=road,vmin=0,vmax=1,cmap='RdYlGn',s=18,picker=5)
        image_ax.set_title('RGB + real LiDAR labels | red: low P(road), green: high')
        with np.load(directory/'image_semantics.npz') as sem:
            heat_ax.imshow(rgb)
            heat_ax.imshow(sem['road'],cmap='RdYlGn',vmin=0,vmax=1,alpha=.55)
        heat_ax.set_title('Full-image road probability')
        raw=data['lidar'][::5,:3]
        space_ax.scatter(*raw.T,c='lightgray',s=.3,alpha=.2)
        space_ax.scatter(*data['xyz'][indices].T,c=road,vmin=0,vmax=1,cmap='RdYlGn',s=8)
        space_ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)',xlim=(0,70.4),ylim=(-40,40),zlim=(-3,3))
        fig.suptitle(fid+' | displayed ground labels '+str(len(indices))+' | semantic disagreement requires visual review')
        detail.set_text('Click a point in the RGB view')
        fig.canvas.draw_idle()
    def pick(event):
        if event.artist is not state['scatter'] or not len(event.ind):
            return
        i=state['indices'][event.ind[0]]
        data=state['data']
        top=np.argsort(data['probabilities'][i])[-3:][::-1]
        detail.set_text('raw point %d | XYZ %s | %s\nboundary=%s | depth gap=%.2f m | GGAH error=%.2f m' % (
            data['raw_index'][i],np.round(data['xyz'][i],2),
            ', '.join(classes[k]+' %.3f'%data['probabilities'][i,k] for k in top),
            data['semantic_boundary'][i],data['same_pixel_depth_gap'][i],
            data['prediction'][i]-data['xyz'][i,2]))
        fig.canvas.draw_idle()
    def move(delta):
        state['index']=(state['index']+delta)%len(ids)
        render()
    def far(_):
        state['far']=not state['far']
        render()
    prev.on_clicked(lambda _:move(-1))
    next_button.on_clicked(lambda _:move(1))
    toggle.on_clicked(far)
    fig.canvas.mpl_connect('pick_event',pick)
    render()
    plt.show()


if __name__=='__main__':
    main()
