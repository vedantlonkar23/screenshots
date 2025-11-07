import math
from collections import defaultdict, Counter

# Step 1: Dataset
data = [
    ("sunny", 85, 85, "FALSE", "no"),
    ("sunny", 80, 90, "TRUE", "no"),
    ("overcast", 83, 86, "FALSE", "yes"),
    ("rainy", 70, 96, "FALSE", "yes"),
    ("rainy", 68, 80, "FALSE", "yes"),
    ("rainy", 65, 70, "TRUE", "no"),
    ("overcast", 64, 65, "TRUE", "yes"),
    ("sunny", 72, 95, "FALSE", "no"),
    ("sunny", 69, 70, "FALSE", "yes"),
    ("rainy", 75, 80, "FALSE", "yes"),
    ("sunny", 75, 70, "TRUE", "yes"),
    ("overcast", 72, 90, "TRUE", "yes"),
    ("overcast", 81, 75, "FALSE", "yes"),
    ("rainy", 71, 91, "TRUE", "no")
]

# Separate data by class
class_data = defaultdict(list)
for outlook, temp, hum, windy, play in data:
    class_data[play].append((outlook, temp, hum, windy))

# Step 2: Compute priors
priors = {}
total = len(data)
for c in class_data:
    priors[c] = len(class_data[c]) / total

# Step 3: Compute mean and std for continuous features (temp, humidity)
stats = defaultdict(dict)
for c, rows in class_data.items():
    temps = [r[1] for r in rows]
    hums = [r[2] for r in rows]
    mean_temp = sum(temps)/len(temps)
    mean_hum = sum(hums)/len(hums)
    std_temp = math.sqrt(sum((x-mean_temp)**2 for x in temps)/len(temps))
    std_hum = math.sqrt(sum((x-mean_hum)**2 for x in hums)/len(hums))
    stats[c]["temp_mean"] = mean_temp
    stats[c]["temp_std"] = std_temp
    stats[c]["hum_mean"] = mean_hum
    stats[c]["hum_std"] = std_hum

# Step 4: Count categorical features (Outlook, Windy)
cat_probs = defaultdict(lambda: defaultdict(Counter))
for c, rows in class_data.items():
    for outlook, temp, hum, windy in rows:
        cat_probs[c]["Outlook"][outlook] += 1
        cat_probs[c]["Windy"][windy] += 1

# Step 5: Gaussian probability function
def gaussian_prob(x, mean, std):
    if std == 0:
        return 1.0 if x == mean else 0.0
    exponent = math.exp(-((x - mean)**2 / (2 * std**2)))
    return (1 / (math.sqrt(2 * math.pi) * std)) * exponent

# Step 6: Predict function
def predict(outlook, temp, hum, windy):
    probs = {}
    for c in priors:
        prob = priors[c]
        # categorical likelihoods
        total_c = len(class_data[c])
        prob *= (cat_probs[c]["Outlook"][outlook] + 1) / (total_c + len(cat_probs[c]["Outlook"]))
        prob *= (cat_probs[c]["Windy"][windy] + 1) / (total_c + len(cat_probs[c]["Windy"]))
        # continuous likelihoods
        prob *= gaussian_prob(temp, stats[c]["temp_mean"], stats[c]["temp_std"])
        prob *= gaussian_prob(hum, stats[c]["hum_mean"], stats[c]["hum_std"])
        probs[c] = prob
    return max(probs, key=probs.get), probs

# Step 7: Test sample
test = ("sunny", 72, 85, "FALSE")
predicted, prob_vals = predict(*test)

print(f"Test sample: Outlook={test[0]}, Temp={test[1]}, Humidity={test[2]}, Windy={test[3]}")
print(f"Predicted Play: {predicted}")
print("\nClass probabilities:")
for c, p in prob_vals.items():
    print(f"  {c}: {p:.8f}")
