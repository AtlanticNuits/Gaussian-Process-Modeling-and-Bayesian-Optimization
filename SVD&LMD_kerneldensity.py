import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
#draw lda kernel density estimate
lda=pd.read_csv("/Users/junlinwang/Desktop/Byesianfianls/lda.csv")
lda_outcome=lda.iloc[:,3].to_numpy()
n_lda=lda_outcome.size
lda_kdensity=gaussian_kde(lda_outcome)
x_lda=np.linspace(lda_outcome.min(),lda_outcome.max(),300)
y_lda=lda_kdensity(x_lda)
plt.style.use("seaborn-v0_8-whitegrid")
plt.plot(x_lda,y_lda,label="lda",linewidth=2.0,color="red")
plt.ylabel('kerney density estimation')
plt.xlabel('ldaoutcomes')
plt.legend()
plt.show()

#draw svm kernel density estimate
svm=pd.read_csv("/Users/junlinwang/Desktop/Byesianfianls/svm.csv")
svm_outcome=svm.iloc[:,3].to_numpy()
n_svm=svm_outcome.size
svm_kdensity=gaussian_kde(svm_outcome)
x_svm=np.linspace(svm_outcome.min(),svm_outcome.max(),300)
y_svm=svm_kdensity(x_svm)
plt.plot(x_svm,y_svm,label="svm",linewidth=2.0,color="green")
plt.ylabel('kerney density estimation')
plt.xlabel('svmoutcomes')
plt.legend()
plt.show()



    




