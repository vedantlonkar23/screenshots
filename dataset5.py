from collections import defaultdict, Counter

# Dataset
data = [
    ("15-20", "high", "no", "fair", "yes"),
    ("20-40", "low", "yes", "fair", "yes"),
    ("40-55", "medium", "yes", "fair", "yes"),
    ("15-20", "low", "no", "fair", "no"),
    ("40-55", "high", "no", "excellent", "yes"),
    ("15-20", "low", "yes", "fair", "yes"),
    ("20-40", "high", "yes", "excellent", "no"),
    ("40-55", "low", "no", "fair", "yes"),
    ("15-20", "high", "yes", "excellent", "yes"),
    ("40-55", "high", "no", "fair", "yes"),
    ("15-20", "low", "yes", "excellent", "no"),
    ("40-55", "high", "yes", "excellent", "no"),
    ("20-40", "medium", "yes", "excellent", "yes"),
    ("15-20", "medium", "yes", "fair", "yes"),
    ("40-55", "high", "yes", "excellent", "yes"),
]

# Separate features and labels
features = [row[:-1] for row in data]
labels = [row[-1] for row in data]

# Get unique attribute values for smoothing
attribute_values = [set(col) for col in zip(*features)]

# Separate data by class
class_data = defaultdict(list)
for x, y in zip(features, labels):
    class_data[y].append(x)

# Compute prior probabilities
priors = {c: len(v)/len(data) for c, v in class_data.items()}

# Compute conditional probabilities P(X_i | class)
conditional_probs = {c: [defaultdict(int) for _ in range(len(features[0]))] for c in class_data}

for c, rows in class_data.items():
    for i in range(len(features[0])):
        col_values = [row[i] for row in rows]
        counts = Counter(col_values)
        total = len(rows)
        for val in attribute_values[i]:
          
            conditional_probs[c][i][val] = (counts[val] + 1) / (total + len(attribute_values[i]))

# Prediction function
def predict(sample):
    probs = {}
    for c in class_data:
        prob = priors[c]
        for i, val in enumerate(sample):
            prob *= conditional_probs[c][i].get(val, 1 / (len(class_data[c]) + len(attribute_values[i])))
        probs[c] = prob
    return max(probs, key=probs.get), probs

# Test a sample
test_sample = ("15-20", "high", "yes", "fair")
prediction, details = predict(test_sample)
print("Test Sample:", test_sample)
print("Predicted Class:", prediction)
print("Class Probabilities:", details)
