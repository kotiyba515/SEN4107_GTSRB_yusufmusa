import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

train_data = datasets.GTSRB(root="data_gtsrb", split="train", download=True, transform=transform)
test_data  = datasets.GTSRB(root="data_gtsrb", split="test", download=True, transform=transform)

train_loader = DataLoader(train_data,batch_size=64,shuffle=True)
test_loader  = DataLoader(test_data,batch_size=64)

NUM_CLASSES=43

class CNN1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,16,3,padding=1)
        self.conv2=nn.Conv2d(16,32,3,padding=1)
        self.pool=nn.MaxPool2d(2,2)
        self.fc1=nn.Linear(32*8*8,128)
        self.fc2=nn.Linear(128,NUM_CLASSES)

    def forward(self,x):
        x=self.pool(torch.relu(self.conv1(x)))
        x=self.pool(torch.relu(self.conv2(x)))
        x=x.view(x.size(0),-1)
        x=torch.relu(self.fc1(x))
        return self.fc2(x)

def accuracy(m,l):
    m.eval()
    c=t=0
    with torch.no_grad():
        for x,y in l:
            x,y=x.to(device),y.to(device)
            p=m(x).argmax(1)
            c+=(p==y).sum().item()
            t+=y.size(0)
    m.train()
    return c/t

model=CNN1().to(device)
crit=nn.CrossEntropyLoss()
opt=optim.Adam(model.parameters(),lr=0.001)

epochs=5
losses=[]
accs=[]

for e in range(epochs):
    run=0
    for x,y in train_loader:
        x,y=x.to(device),y.to(device)
        opt.zero_grad()
        out=model(x)
        loss=crit(out,y)
        loss.backward()
        opt.step()
        run+=loss.item()
    acc=accuracy(model,test_loader)
    losses.append(run)
    accs.append(acc)
    print(e,run,acc)

plt.plot(losses);plt.savefig("loss_model1.png");plt.show()
plt.plot(accs);plt.savefig("acc_model1.png");plt.show()

torch.save(model.state_dict(),"model1.pth")
