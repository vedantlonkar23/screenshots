# K-means clustering implementation in Python

# Given data
total = [334, 332, 321, 290, 326, 287]
k = 2

# Initial centroids (choosing the first and fourth elements)
cent = [total[0], total[3]]
label = [0] * len(total)

# Number of iterations
for _ in range(100):
    # Assign each point to the nearest centroid
    for i in range(len(total)):
        d1 = abs(total[i] - cent[0])
        d2 = abs(total[i] - cent[1])
        label[i] = 0 if d1 < d2 else 1
    
    # Update centroids
    sum_ = [0] * k
    cnt = [0] * k
    for i in range(len(total)):
        sum_[label[i]] += total[i]
        cnt[label[i]] += 1
    
    for j in range(k):
        if cnt[j] > 0:
            cent[j] = sum_[j] / cnt[j]

# Output results
for i in range(len(total)):
    print(f"Student {i + 1} (Total={total[i]}) -> Cluster {label[i] + 1}")


# What is K-Means?

# K-Means is an unsupervised data mining / machine learning algorithm that groups data into K clusters based on similarity.
# d(x,c)=sqrt(x−c)2
#udpate centroid by calculating mean of old centoer and new added 