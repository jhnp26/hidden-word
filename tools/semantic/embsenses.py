import sys,numpy as np
sys.path.insert(0,'C:/Users/User/Downloads/hw-models')
from embed import load,embed
tok,sess=load('C:/Users/User/Downloads/hw-models/e5-small');tok.enable_truncation(48)
L=[l.split('\t') for l in open('C:/Users/User/Downloads/hw-models/senses.tsv',encoding='utf-8').read().split('\n') if l]
T=[f'{r[0]}: {r[3]}' for r in L];o=sorted(range(len(T)),key=lambda i:len(T[i]))
E=embed(tok,sess,[T[i] for i in o],'passage: ',32);X=np.zeros_like(E);X[o]=E
np.save('C:/Users/User/Downloads/hw-models/e5s_senses.npy',X);print('done',X.shape)
