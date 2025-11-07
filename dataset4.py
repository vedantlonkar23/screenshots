import math

# Function to compute Euclidean distance
def dist(a, c):
    return math.sqrt((a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2)

# Dataset: (Salary, Experience)
data = [
    (10000, 2),
    (55000, 3),
    (32000, 1),
    (12000, 5),
    (51500, 2)
]

k = 3  # number of clusters

# Initialize centroids with first 3 data points
cent = [
    [data[0][0], data[0][1]],
    [data[1][0], data[1][1]],
    [data[2][0], data[2][1]]
]

labels = [0] * len(data)

# Run K-means algorithm
for _ in range(100):
    # Assign each point to nearest centroid
    for i in range(len(data)):
        dists = [dist(data[i], c) for c in cent]
        labels[i] = dists.index(min(dists))

    # Update centroids
    newC = [[0, 0] for _ in range(k)]
    cnt = [0] * k

    for i in range(len(data)):
        c = labels[i]
        newC[c][0] += data[i][0]
        newC[c][1] += data[i][1]
        cnt[c] += 1

    for j in range(k):
        if cnt[j] > 0:
            newC[j][0] /= cnt[j]
            newC[j][1] /= cnt[j]

    cent = newC

# Output results
for i in range(len(data)):
    print(f"Employee {i+1} (Salary={data[i][0]}, Exp={data[i][1]}) -> Cluster {labels[i]+1}")