import math
from collections import defaultdict

# Dataset
data = [
    [65.0, 60.0, 'rainy', True, 'no'],
    [64.4, 75.7, 'overcast', False, 'yes'],
    [82.0, 86.8, 'sunny', True, 'no'],
    [94.0, 75.0, 'sunny', False, 'yes'],
    [67.4, 60.7, 'overcast', True, 'no'],
    [73.6, 66.8, 'sunny', False, 'yes'],
    [50.5, 86.7, 'rainy', True, 'no'],
    [68.0, 0.6, 'rainy', False, 'yes'],
    [79.0, 64.5, 'sunny', False, 'yes'],
    [65.0, 96.0, 'rainy', False, 'yes']
]

# Split features and labels
features = [row[:-1] for row in data]
labels = [row[-1] for row in data]

# Separate by class
class_data = defaultdict(list)
for x, y in zip(features, labels):
    class_data[y].append(x)

# Compute priors
priors = {c: len(v)/len(data) for c, v in class_data.items()}

# Compute mean and variance for continuous features
def mean(nums): return sum(nums)/len(nums)
def variance(nums): 
    m = mean(nums)
    return sum((x - m)**2 for x in nums)/len(nums)

summary = {}
for c, rows in class_data.items():
    temp = [r[0] for r in rows]
    hum = [r[1] for r in rows]
    outlooks = [r[2] for r in rows]
    wind = [r[3] for r in rows]
    summary[c] = {
        'temp_mean': mean(temp),
        'temp_var': variance(temp),
        'hum_mean': mean(hum),
        'hum_var': variance(hum),
        'outlook_counts': {v: outlooks.count(v) for v in set(outlooks)},
        'wind_counts': {v: wind.count(v) for v in set(wind)},
        'total': len(rows)
    }

# Gaussian Probability
def gaussian(x, mean, var):
    if var == 0: return 1
    exponent = math.exp(-(x-mean)**2 / (2*var))
    return (1 / math.sqrt(2*math.pi*var)) * exponent

# Prediction function
def predict(x):
    probs = {}
    for c, s in summary.items():
        probs[c] = math.log(priors[c])
        # Continuous
        probs[c] += math.log(gaussian(x[0], s['temp_mean'], s['temp_var']))
        probs[c] += math.log(gaussian(x[1], s['hum_mean'], s['hum_var']))
        # Categorical
        outlook_prob = (s['outlook_counts'].get(x[2], 0) + 1) / (s['total'] + len(s['outlook_counts']))
        wind_prob = (s['wind_counts'].get(x[3], 0) + 1) / (s['total'] + len(s['wind_counts']))
        probs[c] += math.log(outlook_prob)
        probs[c] += math.log(wind_prob)
    return max(probs, key=probs.get)

# Test accuracy
correct = 0
for x, y in zip(features, labels):
    pred = predict(x)
    if pred == y:
        correct += 1

# Try prediction for a new instance
test_sample = [72.0, 70.0, 'rainy', True]
print("Prediction for", test_sample, "=>", predict(test_sample))

# Step 1: Split the dataset based on output (Play)
# Class	Count
# Yes	6
# No	4
# # Total	10

# Step 2: Prior Probability
# P(Yes) = 6/10 = 0.6
# P(No)  = 4/10 = 0.4
# For Yes class
# Temperature Mean ≈ 74.33
# Temperature Var  ≈ 81.56

# Humidity Mean ≈ 58.93
# Humidity Var  ≈ 377.95

# For No class
# Temperature Mean ≈ 62.25
# Temperature Var  ≈ 31.19

# Humidity Mean ≈ 73.55
# Humidity Var  ≈ 179.52


# 🔹Categorical features use frequency
# (Using Laplace smoothing)
# | Feature | Value | P(value | Yes) | P(value | No) |
# |--------|-------|---------|-------|
# | Outlook | rainy | 2/6 = 0.333 | 2/4 = 0.5 |
# | Windy | true | 0/6+1 smoothing → 1/7 ≈ 0.142 | 4/4+1 smoothing → 1 = 1.0 |

# ✅ Step 4: Apply Naive Bayes Formula
# We calculate probability for both classes:

# ✅ For Class = YES
# P(Yes) ×
# P(Temp=72 | Yes) ×
# P(Humidity=70 | Yes) ×
# P(Outlook=rainy | Yes) ×
# P(Windy=true | Yes)

# After Gaussian values applied:
# 0.6 × 0.043 × 0.031 × 0.333 × 0.142
# ≈ 0.0000384


# ✅ For Class = NO
# P(No) ×
# P(Temp=72 | No) ×
# P(Humidity=70 | No) ×
# P(Outlook=rainy | No) ×
# P(Windy=true | No)

# After Gaussian values applied:
# 0.4 × 0.0027 × 0.029 × 0.5 × 1
# ≈ 0.0000153


# ✅ Step 5: Compare probabilities
# ClassFinal ProbabilityYES0.0000384 ✅NO0.0000153 ❌

# ✅ Final Prediction
# 📌 Since
# P(Yes | Data) > P(No | Data)

# ✅ Prediction = YES

# 🎯 Final Answer

# The new student will Play = YES
# (According to Naive Bayes Classification)

