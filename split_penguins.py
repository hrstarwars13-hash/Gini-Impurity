import pandas as pd
from sklearn.model_selection import train_test_split

# Load the penguins dataset
penguins = pd.read_csv('penguins.csv')

# Split the data into train and test sets (70/30 split)
train, test = train_test_split(penguins, test_size=0.3, random_state=42)

# Save the splits to CSV files
train.to_csv('penguins_train.csv', index=False)
test.to_csv('penguins_test.csv', index=False)
