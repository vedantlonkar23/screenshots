# Naive Bayes Classifier (Categorical Data)

# Dataset
data = [
    {"gender": "male", "bank": "sbi", "location": "pune", "deposit": "yes"},
    {"gender": "female", "bank": "hdfc", "location": "mumbai", "deposit": "no"},
    {"gender": "male", "bank": "icici", "location": "nagpur", "deposit": "yes"},
    {"gender": "male", "bank": "boi", "location": "nashik", "deposit": "yes"},
    {"gender": "female", "bank": "sbi", "location": "mumbai", "deposit": "no"},
    {"gender": "male", "bank": "boi", "location": "pune", "deposit": "yes"},
    {"gender": "female", "bank": "rbi", "location": "mumbai", "deposit": "yes"},
    {"gender": "female", "bank": "hdfc", "location": "sangli", "deposit": "no"},
    {"gender": "male", "bank": "icici", "location": "sangli", "deposit": "yes"},
    {"gender": "male", "bank": "boi", "location": "mumbai", "deposit": "no"},
    {"gender": "female", "bank": "rbi", "location": "sangli", "deposit": "yes"},
    {"gender": "male", "bank": "sbi", "location": "mumbai", "deposit": "yes"},
    {"gender": "female", "bank": "rbi", "location": "nagpur", "deposit": "no"},
    {"gender": "male", "bank": "hdfc", "location": "nashik", "deposit": "yes"},
    {"gender": "female", "bank": "icici", "location": "nashik", "deposit": "no"}
]

# Take test input
gender = input("Enter Gender (male/female): ").lower()
bank = input("Enter Bank (sbi/hdfc/icici/boi/rbi): ").lower()
location = input("Enter Location (pune/mumbai/nagpur/nashik/sangli): ").lower()

# Count prior probabilities
yes_count = sum(1 for r in data if r["deposit"] == "yes")
no_count = sum(1 for r in data if r["deposit"] == "no")

p_yes = yes_count / len(data)
p_no = no_count / len(data)

# Conditional probability function
def cond_prob(attr, val, target):
    match = total = 0
    for r in data:
        if r["deposit"] == target:
            total += 1
            if r[attr] == val:
                match += 1
    return match / total if total else 0

# Compute conditional probabilities
pG_yes = cond_prob("gender", gender, "yes")
pB_yes = cond_prob("bank", bank, "yes")
pL_yes = cond_prob("location", location, "yes")

pG_no = cond_prob("gender", gender, "no")
pB_no = cond_prob("bank", bank, "no")
pL_no = cond_prob("location", location, "no")

# Compute final probabilities
prob_yes = p_yes * pG_yes * pB_yes * pL_yes
prob_no = p_no * pG_no * pB_no * pL_no

# Output results
print(f"\nP(Yes) = {prob_yes:.6f},  P(No) = {prob_no:.6f}")
print("Predicted Deposit:", "YES" if prob_yes > prob_no else "NO")