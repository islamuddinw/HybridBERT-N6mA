
import numpy as np

def anf(seq):
    return [seq.count(x)/len(seq) for x in "ACGT"]

def enac(seq):
    return [seq[i:i+2].count('A') for i in range(len(seq)-1)]

def ncp(seq):
    mapping = {'A':[1,1,1],'C':[0,1,0],'G':[1,0,0],'T':[0,0,1]}
    return [v for s in seq for v in mapping[s]]

def eiip(seq):
    mapping = {'A':0.1260,'C':0.1340,'G':0.0806,'T':0.1335}
    return [mapping[s] for s in seq]

def hybrid_features(seq):
    return anf(seq) + enac(seq) + ncp(seq) + eiip(seq)
