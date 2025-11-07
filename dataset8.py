from itertools import combinations

# Step 1: Raw transactions
transactions_raw = [
    "citrus fruit,semi-finished bread,margarine,ready soups",
    "tropical fruit,yogurt,coffee",
    "whole milk",
    "pip fruit,yogurt,cream cheese,meat spreads",
    "other vegetables,whole milk,condensed milk,long life bakery product",
    "whole milk,butter,yogurt,rice,abrasive cleaner",
    "rolls/buns",
    "other vegetables,UHT-milk,rolls/buns,bottled beer,liquor (appetizer)",
    "potted plants",
    "whole milk,cereals",
    "tropical fruit,other vegetables,white bread,bottled water,chocolate",
    "citrus fruit,tropical fruit,whole milk,butter,curd,yogurt,flour,bottled water,dishes",
    "frankfurter,rolls/buns,soda",
    "chicken,tropical fruit",
    "butter,sugar,fruit/vegetable juice,newspapers",
    "fruit/vegetable juice",
    "packaged fruit/vegetables",
    "chocolate",
    "specialty bar",
    "other vegetables",
    "butter milk,pastry",
    "whole milk",
    "tropical fruit,cream cheese,processed cheese,detergent,newspapers",
    "tropical fruit,root vegetables,other vegetables,frozen dessert,rolls/buns,flour,sweet spreads,salty snack,waffles,candy,bathroom cleaner",
    "bottled water,canned beer",
    "yogurt",
    "sausage,rolls/buns,soda,chocolate"
]

# Step 2: Convert to list of lists
transactions = [t.strip().split(",") for t in transactions_raw]

# Step 3: Parameters
min_support = 0.1  # minimum support threshold (10%)
min_confidence = 0.5 # minimum confidence threshold (50%)

# Step 4: Compute Support
def get_support(itemset, transactions):
    count = 0
    for trans in transactions:
        if set(itemset).issubset(set(trans)):
            count += 1
    return count / len(transactions)

# Step 5: Generate Frequent Itemsets
def apriori(transactions, min_support):
    items = sorted(set(item for trans in transactions for item in trans))
    freq_itemsets = []
    k = 1
    current_items = [[i] for i in items]

    while current_items:
        next_items = []
        valid_sets = []
        for itemset in current_items:
            support = get_support(itemset, transactions)
            if support >= min_support:
                valid_sets.append((itemset, support))
        if not valid_sets:
            break
        freq_itemsets.extend(valid_sets)
        # Generate next level
        all_items = [set(v[0]) for v in valid_sets]
        for i in range(len(all_items)):
            for j in range(i+1, len(all_items)):
                union_set = sorted(list(all_items[i] | all_items[j]))
                if len(union_set) == k + 1 and union_set not in next_items:
                    next_items.append(union_set)
        current_items = next_items
        k += 1
    return freq_itemsets

# Step 6: Generate Association Rules
def generate_rules(freq_itemsets, transactions, min_confidence):
    rules = []
    for itemset, support in freq_itemsets:
        if len(itemset) < 2:
            continue
        for i in range(1, len(itemset)):
            for left in combinations(itemset, i):
                right = tuple(sorted(set(itemset) - set(left)))
                support_left = get_support(left, transactions)
                confidence = support / support_left if support_left > 0 else 0
                if confidence >= min_confidence:
                    rules.append((left, right, support, confidence))
    return rules

# Step 7: Run Apriori
freq_itemsets = apriori(transactions, min_support)
rules = generate_rules(freq_itemsets, transactions, min_confidence)

# Step 8: Display Results
print("Frequent Itemsets (min support =", min_support, "):")
for items, support in freq_itemsets:
    print(f"{items} -> support = {support:.2f}")



print("\nAssociation Rules (min confidence =", min_confidence, "):")
for left, right, support, confidence in rules:
    print(f"{list(left)} => {list(right)} | support = {support:.2f}, confidence = {confidence:.2f}")
