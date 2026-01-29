import torch,torch.nn as nn,torch.optim as optim
from torchvision import datasets,transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform=transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

train=datasets.GTSRB("data_gtsrb","train",download=True,transform=transform)
test=datasets.GTSRB("data_gtsrb","test",download=True,transform=transform)

train_loader=DataLoader(train,64,shuffle=True)
test_loader=DataLoader(test,64)

class CNN2(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1=nn.Conv2d(3,32,3,padding=1)
        self.b1=nn.BatchNorm2d(32)
        self.c2=nn.Conv2d(32,64,3,padding=1)
        self.b2=nn.BatchNorm2d(64)
        self.c3=nn.Conv2d(64,128,3,padding=1)
        self.b3=nn.BatchNorm2d(128)
        self.p=nn.MaxPool2d(2,2)
        self.d=nn.Dropout(0.5)
        self.f1=nn.Linear(128*4*4,256)
        self.f2=nn.Linear(256,43)

    def forward(self,x):
        x=self.p(torch.relu(self.b1(self.c1(x))))
        x=self.p(torch.relu(self.b2(self.c2(x))))
        x=self.p(torch.relu(self.b3(self.c3(x))))
        x=x.view(x.size(0),-1)
        x=self.d(torch.relu(self.f1(x)))
        return self.f2(x)

def acc(m,l):
    m.eval();c=t=0
    with torch.no_grad():
        for x,y in l:
            x,y=x.to(device),y.to(device)
            p=m(x).argmax(1)
            c+=(p==y).sum().item()
            t+=y.size(0)
    m.train()
    return c/t

m=CNN2().to(device)
opt=optim.Adam(m.parameters(),lr=0.001)
crit=nn.CrossEntropyLoss()

losses=[];accs=[]
for e in range(5):
    run=0
    for x,y in train_loader:
        x,y=x.to(device),y.to(device)
        opt.zero_grad()
        o=m(x);l=crit(o,y)
        l.backward();opt.step()
        run+=l.item()
    a=acc(m,test_loader)
    losses.append(run);accs.append(a)
    print(e,run,a)

plt.plot(losses);plt.savefig("loss_model2.png");plt.show()
plt.plot(accs);plt.savefig("acc_model2.png");plt.show()

torch.save(m.state_dict(),"model2.pth")
