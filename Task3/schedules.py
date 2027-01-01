
def gpipe_schedule(rank, world, m):
    schedule = []

    # all forwards
    for i in range(m):
        schedule.append(("F", i))

    # all backwards
    for i in reversed(range(m)):
        schedule.append(("B", i))

    return schedule

def onef1b_schedule(rank, world, m):
    schedule=[]

    warmup = world- rank -1

    #warmup forwards
    for i in range(warmup):
        schedule.append(("F", i))

    #Steady state: 1f, 1b
    for i in range (warmup, m):
        schedule.append(("F", i))
        schedule.append(("B", i-warmup))

    #Remaining backwards
    for i in range(m-warmup, m):
        schedule.append(("B", i))

    return schedule   
