import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
from collections import Counter
from copy import copy

def Gaussian_elimination(Mat):
    # Gaussian elimination for N1 * N2 matrix, elements 0 or 1
    N1=len(Mat)
    N2=len(Mat[0])
    Mat%=2
    for i in range(N1):
        for j in range(N2):
            if Mat[i][j]==1:
                for k in range(N1):
                    if k!=i and Mat[k][j]==1:
                        Mat[k]=np.logical_xor(Mat[k],Mat[i])
                break
    Mat%=2
    return Mat

def Rank(Mat):
    Mat1=copy(Mat)
    Mat1=Gaussian_elimination(Mat1)
    return np.sum([np.sum(Mat1[i])!=0 for i in range(len(Mat1))])

# Mat=np.array([[0,0,1,1,1,0],[0,1,0,1,0,1],[1,0,1,0,1,0],[1,1,0,0,0,1]])
# print(Rank(Mat))
# print(Mat)


def commute(g1,g2):
    if sum([g1[(i+2)%4]*g2[i] for i in range(4)])%2==0:
        return True
    else:
        return False
    
def anti_commute(g1,g2):
    if sum([g1[(i+2)%4]*g2[i] for i in range(4)])%2==1:
        return True
    else:
        return False
    
def pure_initial_state(N):
    Mat=np.zeros((N,2*N),dtype=int)
    Mat[:,N:]=np.eye(N)
    return Mat    

def mixed_initial_state(N):
    Mat=np.zeros((2*N,4*N),dtype=int)
    Mat[:N,:N]=np.eye(N)
    Mat[:N,N:2*N]=np.eye(N)
    Mat[N:2*N,2*N:3*N]=np.eye(N)
    Mat[N:2*N,3*N:]=np.eye(N)
    return Mat

def initial_state(N):
    Mat=np.zeros((N,2*N),dtype=int)
    Mat[:,N:]=np.eye(N)
    return Mat

def random_g1234():
    g1=np.zeros(4,dtype=int)
    while not(np.sum(g1)!=0):
        g1=np.random.randint(0,2,4)
    g2=np.zeros(4,dtype=int)
    while not(anti_commute(g1,g2) and np.sum(g2)!=0):
        g2=np.random.randint(0,2,4)
    g3=np.zeros(4,dtype=int)
    while not(commute(g1,g3) and commute(g2,g3) and sum(g3)!=0):
        g3=np.random.randint(0,2,4)
    g4=np.zeros(4,dtype=int)
    while not(commute(g1,g4) and commute(g2,g4) and anti_commute(g3,g4) and sum(g4)!=0):
        g4=np.random.randint(0,2,4)
    return g1,g2,g3,g4

def random_unitary(Generators_mat,i,j):
    N=len(Generators_mat)
    # randomly choose the g1, g1!=0
    g1=np.zeros(4,dtype=int)
    while np.sum(g1)==0:
        g1=np.random.randint(0,2,4)

    # randomly choose the g2, g2 should be anti-commute to g1
    g2 = np.zeros(4,dtype=int)
    g1_nonzero_index=np.random.choice([i for i in range(4) if g1[i]==1])
    g2[(g1_nonzero_index+2)%4]=1
    for g2_index in range(4):
        if g2_index!=(g1_nonzero_index+2)%4:
            g2[g2_index]=np.random.randint(0,2)
            g2[(g1_nonzero_index+2)%4]+=g2[g2_index]*g1[(g2_index+2)%4]
    g2%=2

    # randomly choose the g3, g3 should be commute to g1 and g2, g3!=0
    g3 = np.zeros(4,dtype=int)
    g3_mat=np.array([np.append(g1,0),np.append(g2,0)])
    g3_mat=Gaussian_elimination(g3_mat)

    for g3_index in range(4):
        if g3_mat[0][(g3_index+2)%4]==1 and g3_mat[1][(g3_index+2)%4]==0:
            g3_index_1=g3_index
        elif g3_mat[0][(g3_index+2)%4]==0 and g3_mat[1][(g3_index+2)%4]==1:
            g3_index_2=g3_index
    valid_indices = [i for i in range(4) if i != g3_index_1 and i != g3_index_2]
    while(sum(g3)==0):
        for g3_index in valid_indices:
            g3[g3_index]=np.random.randint(0,2)
    for g3_index in range(4):
        if g3_index != g3_index_1 and g3_index != g3_index_2:
            g3[g3_index_1] += g3[g3_index] * g3_mat[0][(g3_index+2)%4]
            g3[g3_index_2] += g3[g3_index] * g3_mat[1][(g3_index+2)%4]
    g3%=2
    #determin g4,g4 should be commute to g1,g2, and anti-commute to g3
    g4 = np.zeros(4,dtype=int)
    g4_mat=np.array([np.append(g1,0),np.append(g2,0),np.append(g3,1)])

    g4_mat=Gaussian_elimination(g4_mat)

    for g4_index in range(4):
        if g4_mat[0][(g4_index+2)%4]==1 and g4_mat[1][(g4_index+2)%4]==0 and g4_mat[2][(g4_index+2)%4]==0:
            g4_index_1=g4_index
        elif g4_mat[0][(g4_index+2)%4]==0 and g4_mat[1][(g4_index+2)%4]==1 and g4_mat[2][(g4_index+2)%4]==0:
            g4_index_2=g4_index
        elif g4_mat[0][(g4_index+2)%4]==0 and g4_mat[1][(g4_index+2)%4]==0 and g4_mat[2][(g4_index+2)%4]==1:
            g4_index_3=g4_index
    g4_index_rand=[i for i in range(4) if i != g4_index_1 and i != g4_index_2 and i != g4_index_3][0]
    g4[g4_index_rand]=np.random.randint(0,2)
    g4[g4_index_1]=g4_mat[0][(g4_index_rand+2)%4]*g4[g4_index_rand]+g4_mat[0][4]
    g4[g4_index_2]=g4_mat[1][(g4_index_rand+2)%4]*g4[g4_index_rand]+g4_mat[1][4]
    g4[g4_index_3]=g4_mat[2][(g4_index_rand+2)%4]*g4[g4_index_rand]+g4_mat[2][4]
    g4%=2

    for k in range(N):
        Generators_mat_ki=g1[0]*Generators_mat[k][i]+g3[0]*Generators_mat[k][j]+g2[0]*Generators_mat[k][i+N]+g4[0]*Generators_mat[k][j+N]
        Generators_mat_kj=g1[1]*Generators_mat[k][i]+g3[1]*Generators_mat[k][j]+g2[1]*Generators_mat[k][i+N]+g4[1]*Generators_mat[k][j+N]
        Generators_mat_kiN=g1[2]*Generators_mat[k][i]+g3[2]*Generators_mat[k][j]+g2[2]*Generators_mat[k][i+N]+g4[2]*Generators_mat[k][j+N]
        Generators_mat_kjN=g1[3]*Generators_mat[k][i]+g3[3]*Generators_mat[k][j]+g2[3]*Generators_mat[k][i+N]+g4[3]*Generators_mat[k][j+N]
        Generators_mat[k][i]=Generators_mat_ki
        Generators_mat[k][j]=Generators_mat_kj
        Generators_mat[k][i+N]=Generators_mat_kiN
        Generators_mat[k][j+N]=Generators_mat_kjN
    Generators_mat%=2
    return Generators_mat

def get_entropy(Generators_mat,subregion_list):
    N=len(Generators_mat)
    subregion_indices=subregion_list+[i+N for i in subregion_list]
    subregion_len=len(subregion_list)
    entropy=0
    entropy=-subregion_len+Rank(Generators_mat[:,subregion_indices])
    return entropy

def measure(Generators_mat,i):
    anti_commute_row_indices=[]
    N=len(Generators_mat)
    for row_index in range(len(Generators_mat)):
        if Generators_mat[row_index][i]==1:
            anti_commute_row_indices.append(row_index)
    if len(anti_commute_row_indices)==0:
        return Generators_mat
    elif len(anti_commute_row_indices)==1:
        Generators_mat[anti_commute_row_indices[0]]=np.zeros(2*N,dtype=int)
        Generators_mat[anti_commute_row_indices[0]][i+N]=1
    else:
        Generators_update=[Generators_mat[anti_commute_row_indices[k]]+Generators_mat[anti_commute_row_indices[k+1]] for k in range(len(anti_commute_row_indices)-1)]
        Generators_mat[anti_commute_row_indices[0]]=np.zeros(2*N,dtype=int)
        Generators_mat[anti_commute_row_indices[0]][i+N]=1
        for k in range(len(Generators_update)):
            Generators_mat[anti_commute_row_indices[k+1]]=Generators_update[k]
    Generators_mat%=2
    return Generators_mat

if __name__ == '__main__':
    N_list=[2**i for i in range(6,10)]
    measure_probability_list=[0.05,0.1,0.2]
    for N in N_list:
        for measure_probability in measure_probability_list:
            Generators_mat=initial_state(N)
            L_list=[N//2,N//4,N//8,N//16,N*5//8]
            subregion_lists=[list(range(L)) for L in L_list]
            entropy_lists=[]
            time_list=np.array(range(int(100*np.log2(N))-200))
            for time in time_list:
                odd=time%2
                for i in range(N//2):
                    unitary_index=(i*2+odd)%N
                    Generators_mat=random_unitary(Generators_mat,unitary_index,(unitary_index+1)%N)

                for i in range(N):
                    randomnumber=np.random.rand()
                    if randomnumber<measure_probability:
                        Generators_mat=measure(Generators_mat,i)
                time+=1
                entropy_list=[]
                for subregion_list in subregion_lists:
                    entropy_list.append(get_entropy(Generators_mat,subregion_list))
                entropy_lists.append(entropy_list)
            entropy_lists=np.array(entropy_lists)
            plt.figure()
            for i in range(len(subregion_lists)):
                plt.plot(time_list,entropy_lists[:,i],label='L='+str(len(subregion_lists[i])))
            plt.legend()
            plt.xlabel(r't')
            plt.ylabel(r'$S_L$')
            plt.title(r'$N=$'+str(N)+r'$,p=$'+str(measure_probability))
            plt.savefig('N='+str(N)+',p='+str(measure_probability)+'.pdf')
            plt.savefig('N='+str(N)+',p='+str(measure_probability)+'.png')
