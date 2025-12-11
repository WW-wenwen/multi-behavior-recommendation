# Cross-behavior Knowledge Modeling Based on Mixture-of-Experts for Multi-behavior Recommendation (CKMME)

## Environment
Python 3.6.13. 
The required packages are as follows:
* nvidia-tensorflow == 1.15.4+nv20.10
* tensorflow-determinism == 0.3.0
* numpy == 1.19.5
* scipy == 1.7.3

## Dataset
We provide the processed dataset: beibei, taobao and tmall.

## An example to run
* beibei
```
python ckmme.py --data beibei --gnn_layer "[1, 1, 1]" --gnn_mtl_layer "[1, 1, 1]" --ssl_temp 0.1
```
* taobao
'''
python ckmme.py --data taobao --gnn_layer "[4, 3, 1]" --gnn_mtl_layer "[4, 3, 1]" --ssl_temp 0.15
'''
* tmall
'''
python ckmme.py --data tmall --gnn_layer "[5, 1, 1, 1]" --gnn_mtl_layer "[5, 1, 1, 1]" --ssl_temp 0.1
'''