# Dataset with courses and results
students = [
    {'courses': [60, 65, 55, 50, 50, 54], 'result': 'PASS'},
    {'courses': [70, 54, 46, 48, 58, 56], 'result': 'PASS'},
    {'courses': [60, 55, 40, 50, 40, 76], 'result': 'PASS'},
    {'courses': [60, 55, 30, 50, 40, 55], 'result': 'FAIL'},
    {'courses': [60, 55, 45, 60, 40, 66], 'result': 'PASS'},
    {'courses': [60, 55, 65, 50, 20, 37], 'result': 'FAIL'}
]

# Binning function: divides numeric values into equal-width bins
def binning(values, bins):
    min_value = min(values)
    max_value = max(values)
    width = (max_value - min_value) / bins
    binned = []
    for v in values:
        bin_num = int((v - min_value) / width) if width > 0 else 0
        if bin_num == bins:  # include max value in last bin
            bin_num = bins - 1
        binned.append(bin_num)
    return binned

bins = 3  # number of bins
num_courses = len(students[0]['courses'])

# Separate columns for each course
course_columns = [[] for _ in range(num_courses)]
for student in students:
    for i, score in enumerate(student['courses']):
        course_columns[i].append(score)

# Apply binning independently to each course
binned_columns = [binning(col, bins) for col in course_columns]

# Replace original scores with binned values
for i, student in enumerate(students):
    student['binned_courses'] = [binned_columns[j][i] for j in range(num_courses)]

# Calculate class prior probabilities
class_counts = {}
for student in students:
    c = student['result']
    class_counts[c] = class_counts.get(c, 0) + 1
total_students = len(students)
priors = {c: class_counts[c] / total_students for c in class_counts}

# Calculate likelihood P(feature=bin | class) with Laplace smoothing
likelihoods = {c: [{} for _ in range(num_courses)] for c in class_counts}
for student in students:
    c = student['result']
    for i, binned_val in enumerate(student['binned_courses']):
        likelihoods[c][i][binned_val] = likelihoods[c][i].get(binned_val, 0) + 1

# Apply Laplace smoothing and convert counts to probabilities
for c in likelihoods:
    for i in range(num_courses):
        total_c = class_counts[c]
        for b in range(bins):
            count = likelihoods[c][i].get(b, 0)
            likelihoods[c][i][b] = (count + 1) / (total_c + bins)

# Naive Bayes classifier function
def classify(sample_binned):
    max_prob = -1
    predicted_class = None
    for c in priors:
        prob = priors[c]
        for i, val in enumerate(sample_binned):
            prob *= likelihoods[c][i].get(val, 1 / (class_counts[c] + bins))
        if prob > max_prob:
            max_prob = prob
            predicted_class = c
    return predicted_class

# Test classifier on training data
for idx, student in enumerate(students):
    pred = classify(student['binned_courses'])
    print(f"Student {idx+1}: Actual={student['result']}, Predicted={pred}")
