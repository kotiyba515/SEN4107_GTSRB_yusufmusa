import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
from train_model2 import CNN2,test_loader,device

model=CNN2().to(device)
model.load_state_dict(torch.load("model2.pth"))

y_true=[]
y_pred=[]

model.eval()
with torch.no_grad():
    for x,y in test_loader:
        p=model(x.to(device)).argmax(1).cpu()
        y_true.extend(y)
        y_pred.extend(p)

cm=confusion_matrix(y_true,y_pred)
sns.heatmap(cm)
plt.savefig("confusion.png")
plt.show()
