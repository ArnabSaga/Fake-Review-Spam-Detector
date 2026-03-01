import random
import csv

genuine_templates = [
    "Great product, works as expected.",
    "Good quality and fast delivery.",
    "Satisfied with the purchase.",
    "Product matches the description.",
    "Very useful and affordable.",
    "Decent quality for the price.",
    "Arrived on time and well packaged.",
    "Customer service was helpful.",
    "Highly recommend this product.",
    "Value for money."
]

fake_templates = [
    "BUY NOW!!! BEST PRODUCT EVER!!!",
    "Amazing amazing amazing amazing!!!",
    "Click here http://spam.com/ BEST DEAL!!!",
    "LIMITED OFFER!!! BUY BUY BUY!!!",
    "100% guaranteed!!! Works perfectly!!!",
    "Best product in the world!!!",
    "Don't miss this!!! http://fake-link.com/",
    "Unbelievable deal!!! Act now!!!",
    "Cheap cheap cheap!!! Must buy!!!",
    "Super super super!!!"
]

rows = []

# Generate 500 genuine
for i in range(500):
    text = random.choice(genuine_templates)
    rating = random.choice([3, 4, 5])
    rows.append([text, 0, rating, f"userg{i}", f"product_{random.randint(1,50)}"])

# Generate 500 fake
for i in range(500):
    text = random.choice(fake_templates)
    rating = random.choice([1, 5])
    rows.append([text, 1, rating, f"userf{i}", f"product_{random.randint(1,50)}"])

random.shuffle(rows)

with open("data/raw/reviews.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["review_text", "label", "rating", "reviewer_id", "product_id"])
    writer.writerows(rows)

print("✅ Generated 1000 review dataset successfully!")