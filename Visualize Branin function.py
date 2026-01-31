import  numpy as np
import matplotlib.pyplot as plt

#1.1  Visualize Branin function over[-5,10]x[0,15]
X1=np.arange(-5,10,0.015)
X2=np.arange(0,15,0.015)
X1,X2=np.meshgrid(X1,X2)
B=(X2-5.1/(4*np.pi*np.pi)*X1*X1+5/np.pi*X1-6)**2+10*(1-1/(8*np.pi))*np.cos(X1)+10
im1=plt.imshow(
    B,
    extent=[X1.min(), X1.max(), X2.min(), X2.max()],
    origin="lower",
    cmap="inferno",
    aspect="auto"
)
epsilon = 0.00015
min_mask = B <= B.min() + epsilon
x1_mins = X1[min_mask]
x2_mins = X2[min_mask]
plt.scatter(
    x1_mins,
    x2_mins,
    c="cyan",
    s=80,
    edgecolors="black",
    label="Global Minima"
)
for x, y in zip(x1_mins, x2_mins):
    plt.text(
        x-1.8, 
        y,     
        f"({x:.2f}, {y:.2f})",
        color="white",
        fontsize=8
    )
cbar=plt.colorbar(im1)
cbar.set_ticks([B.min(), B.max()])
cbar.set_ticklabels([f"min={B.min():.2f}", f"max={B.max():.2f}"])
plt.xlabel("X1")
plt.ylabel("X2")
plt.title("Branin Heatmap")
plt.scatter(x1_mins, x2_mins, c="cyan", s=80, marker="o")
plt.show()
plt.close()

#1.2 stationery test I computed the difference between the neighbor points
i=1
S=np.zeros((1000,1000))
    #compute
while i <999: 
    j=1
    while j<999:
        S[i,j]=1/6*((B[i,j]-B[i-1,j-1])**2+(B[i,j]-B[i-1,j])**2+(B[i,j]-B[i,j-1])**2+(B[i,j]-B[i+1,j+1])**2+(B[i,j]-B[i+1,j])**2+(B[i,j]-B[i,j+1])**2)
        j+=1
    i+=1
plt.figure(figsize=(6, 5))
im2=plt.imshow(
    S,cmap='hot',
    extent=[X1.min(), X1.max(), X2.min(), X2.max()]
)
plt.colorbar(im2)
plt.xlabel("X1")
plt.ylabel("X2")
plt.show()





