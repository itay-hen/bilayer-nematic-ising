import numpy as np
from functools import reduce
def exact(beta,d,x,k):
    I,X,Y,Z = [np.array(a) for a in ([[1,0],[0,1]],[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]])]
    def op(i,p):return reduce(np.kron,[p/2 if j==i else I for j in range(8)])
    S=[[op(i,p) for p in (X,Y,Z)] for i in range(8)]
    def dot(i,j):return sum(a@b for a,b in zip(S[i],S[j]))
    H=np.zeros((256,256),complex)
    D=[]
    for i in (0,2,4,6):
        j=(i+2)%8
        a,b=dot(i,j),dot(i+1,j+1)
        H+=d*dot(i,i+1)-a-b+x*(dot(i,j+1)+dot(i+1,j))-2*a@b
        D.append(S[i][2]-S[i+1][2])
    e,V=np.linalg.eigh(H)
    p=np.exp(-beta*(e-min(e)));p/=sum(p)
    def av(a):return np.sum((V.conj().T@a@V).diagonal()*p).real
    A=sum(m@m for m in D)/4
    M=sum(D)/4
    F=np.linalg.matrix_power(A,k)
    v=np.array([av(F),av(F@M@M),av(F@M@M@M@M)])
    return v
if __name__=="__main__":
 for k in (0,2,6):
    a,b,c=exact(2,-2,1.5,k)
    print(b/a,c/a,1-c*a/b**2/3)
