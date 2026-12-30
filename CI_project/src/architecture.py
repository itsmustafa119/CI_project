"""Q1.1: print and export each layer's actual shape and configuration."""
import csv, torch
from .model import Autoencoder
from .paths import Q1, Q4, TEST_RESULTS
def describe():
    model=Autoencoder(32).eval()
    x=torch.zeros(1,1,28,28)
    rows=[]
    print('Input shape:',tuple(x.shape))
    with torch.no_grad():
        for block, layers in model.named_children():
            for layer in layers:
                x=layer(x)
                d={'block':block,'layer':type(layer).__name__,'output_shape':str(tuple(x.shape)),
                   'activation':type(layer).__name__ if isinstance(layer,(torch.nn.ReLU,torch.nn.Sigmoid)) else 'None',
                   'filters':getattr(layer,'out_channels','-'),'kernel':getattr(layer,'kernel_size','-'),
                   'stride':getattr(layer,'stride','-'),'padding':getattr(layer,'padding','-'),
                   'output_padding':getattr(layer,'output_padding','-'),
                   'parameters':sum(p.numel() for p in layer.parameters())}
                rows.append(d)
                print(block,layer,'->',tuple(x.shape))
    assert tuple(x.shape)==(1,1,28,28)
    with (Q1/'architecture.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print('Total parameters:',sum(p.numel() for p in model.parameters()))
if __name__=='__main__': describe()
