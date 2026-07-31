

import numpy as np
import pandas as pd

# %matplotlib inline
import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')

import warnings
warnings.filterwarnings("ignore")



penguins = pd.read_csv("https://raw.githubusercontent.com/amandakube/Data118LectureImages/main/penguins_size.csv")
penguins.groupby('species').mean(numeric_only=True)

"""
I want to investigate whether there is a meaniningful difference between flipper lengths for different 
species of penguin.
let's focus on Gentoo and Chinstrap penguins.
What is my null hypothesis?
h0 :Gentoo Flipper_length = Chinstrap Flipper_length

we have 3 option for an alternative hypothesis
HA : Gentoo flipper_length != Chainstrap Flipper_length
HA : Gentoo flipper_length > Chinstrap flipper_length
HA : Gentoo flipper_length < Chinstrap flipper_length

Our data doesn't support Gentoo Flipper_length < Chainstrap Flipper_length

we've got H0 and HA

now we need a test statistic ...
We can use difference in average flipper length

"""

flipper_table = penguins.groupby('species').mean(numeric_only=True)[['flipper_length_mm']]
print(flipper_table)

my_test_stat = np.mean(penguins[penguins['species']=="Gentoo"]['flipper_length_mm']) - np.mean(penguins[penguins['species']=="Chinstrap"]['flipper_length_mm'])
print(my_test_stat)

"""
Let's assume the null hypothesis is true ...
Then mixing up the species of the two penguins shouldn't matter ..
the flipper lengths are not unique to the species
"""

penguins_small = penguins.loc[(penguins.species == 'Chinstrap') | (penguins.species == 'Gentoo')]

flippers = penguins_small[['flipper_length_mm']]
species_labels = penguins_small['species'].values

differences = np.array([])

for i in np.arange(5000):
    shuffled_flippers = flippers.sample(len(flippers),replace=False)['flipper_length_mm'].values
    shuffled_df=pd.DataFrame({"Shuffled Flippers":shuffled_flippers,"Label":species_labels})
    test_stat = np.mean(shuffled_df[shuffled_df['Label']=="Gentoo"]['Shuffled Flippers']) - np.mean(shuffled_df[shuffled_df['Label']=="Chinstrap"]['Shuffled Flippers']) 
    differences = np.append(differences, test_stat)
    
plt.hist(differences)
plt.title("Difference in Average Flipper Length")
plt.ylabel("Frequency")
plt.xlim([-6, 22])
plt.scatter(my_test_stat, -30, color='red', s=50)
# plt.show()

"""Does our test statistic look like it comes from this 
distribution of test statistics created assuming the null 
hypothesis is ture ?
"""

p_value = sum(differences >= my_test_stat)/5000
print(p_value)

"""This looks weird but makes sense ..."""
"""what is the p-value if we are testing the one-sided alternative ?
What decision should we make based on that p-value and a significance level of 00.5?
Does our decision change if we use the two sided alternative ?
"""

"""
The p-value 0 so we reject the null given a significance level of 0.05.
the p-value stays 0 if we conduct a two sided test !
Let's compare the body mass of Adelie and Chinstrap penguind using the following hypotheses:
H0: Adelie body mass == body mass
HA: Adelie body mass < Chinstrap body mass
"""
 

# Observed test statistic:
# Chinstrap mean body mass - Adelie mean body mass
penguins_small = penguins.loc[
    penguins["species"].isin(["Chinstrap", "Adelie"]),
    ["species", "body_mass_g"]
].dropna()

my_test_stat = (
    penguins_small.loc[
        penguins_small["species"] == "Chinstrap",
        "body_mass_g"
    ].mean()
    -
    penguins_small.loc[
        penguins_small["species"] == "Adelie",
        "body_mass_g"
    ].mean()
)

print("Observed test statistic:", my_test_stat)

mass = penguins_small["body_mass_g"].values
species_labels = penguins_small["species"].values

differences = np.array([])

for i in np.arange(5000):

    # Shuffle all body-mass values
    shuffled_mass = np.random.permutation(mass)

    shuffled_df = pd.DataFrame({
        "Shuffled Mass": shuffled_mass,
        "Label": species_labels
    })

    test_stat = (
        shuffled_df.loc[
            shuffled_df["Label"] == "Chinstrap",
            "Shuffled Mass"
        ].mean()
        -
        shuffled_df.loc[
            shuffled_df["Label"] == "Adelie",
            "Shuffled Mass"
        ].mean()
    )

    differences = np.append(differences, test_stat)

plt.figure(figsize=(9, 5))
plt.hist(differences, bins=30)
plt.title("Difference in Average Body Mass")
plt.xlabel("Chinstrap Mean − Adelie Mean")
plt.ylabel("Frequency")
plt.axvline(my_test_stat, color="red", linewidth=2)
plt.show()

p_value = np.mean(differences >= my_test_stat)

print("P-value:", p_value)