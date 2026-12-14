
from common import *

rank, world, device = init_dist()

if rank==0:
    t = torch.randn(3, device=device)
    print("Rank 0 sending:", t)
    dist.send(t, dst=1)

    dist.recv(t, src=1)
    print("Rank 0 received back:", t)    

elif rank==1:
    t = torch.zeros(3, device=device)
    dist.recv(t, src=0)
    print("Rank 1 received: ", t)

    t = t+1
    dist.send(t, dst=0)

dist.destroy_process_group()  
