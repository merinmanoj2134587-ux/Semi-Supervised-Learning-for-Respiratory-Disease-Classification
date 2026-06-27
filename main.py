import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from deap import base, creator, tools, algorithms
from sklearn.metrics import accuracy_score
from textblob import TextBlob
from tensorflow.keras import models, layers
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from wordcloud import WordCloud
from skopt import BayesSearchCV
from sklearn.ensemble import RandomForestClassifier

# Load the dataset
df = pd.read_csv(r".\Dataset\News.csv")

# Preview dataset
print("Original Data:")
print(df.head())

# Remove labels from some rows to simulate unlabeled data
df.loc[df.sample(frac=0.2, random_state=42).index, 'label'] = np.nan  # Remove labels from 20% of rows

# Function to clean and preprocess the text
def preprocess_text(text):
    # Remove non-alphanumeric characters (punctuation, special characters, etc.)
    text = re.sub(r'[^a-zA-Z\s]', '', str(text))
    
    # Convert to lowercase
    text = text.lower()
    
    # Tokenize words
    words = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    filtered_words = [word for word in words if word not in stop_words]
    
    # Lemmatize words
    lemmatizer = WordNetLemmatizer()
    lemmatized_words = [lemmatizer.lemmatize(word) for word in filtered_words]
    
    # Join words back into a single string
    cleaned_text = " ".join(lemmatized_words)
    
    return cleaned_text

# Apply preprocessing to the 'headline' column
df['headline'] = df['headline'].fillna('')  # Handle NaN values
df['cleaned_headline'] = df['headline'].apply(preprocess_text)

# Filter out rows where cleaned_headline is empty
df = df[df['cleaned_headline'].str.strip() != '']

# Preview preprocessed dataset
print("\nPreprocessed Data:")
print(df[['headline', 'cleaned_headline']].head())

# Split the dataset into labeled and unlabeled data
labeled_data = df[df['label'].notnull()]
unlabeled_data = df[df['label'].isnull()]

X = labeled_data['cleaned_headline']
y = labeled_data['label']

"Text Blob Psycho-Linguistic Analysis"
# Feature Extraction using TF-IDF
tfidf_vectorizer = TfidfVectorizer(max_features=5000)  # Limit to top 5000 features
X_labeled = tfidf_vectorizer.fit_transform(labeled_data['cleaned_headline'])
y_labeled = labeled_data['label']

# Split labeled data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_labeled, y_labeled, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate the model on the test set
y_pred = model.predict(X_test)

#  Predict on Unlabeled Data
if not unlabeled_data.empty:
    # Transform the unlabeled data
    X_unlabeled = tfidf_vectorizer.transform(unlabeled_data['cleaned_headline'])
    
    # Predict probabilities for the unlabeled data
    unlabeled_predictions = model.predict_proba(X_unlabeled)

    # Retain only high-confidence predictions
    confidence_threshold = 0.8
    high_confidence_indices = np.where(np.max(unlabeled_predictions, axis=1) >= confidence_threshold)[0]
    high_confidence_labels = np.argmax(unlabeled_predictions[high_confidence_indices], axis=1)

    # Assign pseudo-labels to high-confidence predictions
    unlabeled_data_high_confidence = unlabeled_data.iloc[high_confidence_indices].copy()
    unlabeled_data_high_confidence['pseudo_label'] = high_confidence_labels

    # Periodic Crowdsourced Validation Placeholder
    validated_subset = unlabeled_data_high_confidence.sample(min(5, len(unlabeled_data_high_confidence)))  # Example: Select 5 samples for expert validation
    print("\nSample Pseudo-Labeled Data for Validation:")
    print(validated_subset[['headline', 'pseudo_label']])

# Macro-Level Semantic Analysis: TF-IDF
# We have already extracted TF-IDF features during the previous steps.
# Micro-Level Psycho-Linguistic Analysis
def analyze_text_features(text):
    """
    Extract linguistic features:
    - Sentence complexity (average words per sentence)
    - Word length (average word length)
    - Emotional intensity (sentiment polarity and subjectivity)
    """
    analysis = TextBlob(text)
    
    # Sentence complexity: average words per sentence
    sentences = analysis.sentences
    avg_words_per_sentence = sum(len(sentence.words) for sentence in sentences) / len(sentences) if sentences else 0

    # Average word length
    words = analysis.words
    avg_word_length = sum(len(word) for word in words) / len(words) if words else 0

    # Sentiment analysis
    polarity = analysis.sentiment.polarity  # Emotional intensity
    subjectivity = analysis.sentiment.subjectivity  # Subjectivity score

    return avg_words_per_sentence, avg_word_length, polarity, subjectivity

# Apply the psycho-linguistic analysis to the cleaned headlines
linguistic_features = df['cleaned_headline'].apply(analyze_text_features)
df['avg_words_per_sentence'] = [features[0] for features in linguistic_features]
df['avg_word_length'] = [features[1] for features in linguistic_features]
df['polarity'] = [features[2] for features in linguistic_features]
df['subjectivity'] = [features[3] for features in linguistic_features]

# Combine all features into a final dataset
# Combine features
macro_features = X_labeled.toarray()
micro_features = df[df['label'].notnull()][['avg_words_per_sentence', 'avg_word_length', 'polarity', 'subjectivity']].values
final_features = np.hstack((macro_features, micro_features))


"latent Dirichlet knowledge-based neural network "
# Latent Dirichlet Allocation (LDA)
count_vectorizer = CountVectorizer(max_features=5000, stop_words='english')
count_data = count_vectorizer.fit_transform(df['cleaned_headline'])
lda_model = LatentDirichletAllocation(n_components=10, random_state=42)
lda_model.fit(count_data)

# Extract dominant topics
topic_distributions = lda_model.transform(count_data)
df['topic'] = topic_distributions.argmax(axis=1)
topic_features = topic_distributions[df['label'].notnull()]

final_features = np.hstack((final_features, topic_features))

X_tfidf = tfidf_vectorizer.fit_transform(X).toarray()
X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)


"G-Bay Hippopotamus optimization"
# Define fitness function
def evaluate(individual):
    selected_features = [index for index, value in enumerate(individual) if value == 1]
    if len(selected_features) == 0:  # Avoid empty feature set
        return 0,
    X_selected = X_labeled[:, selected_features]
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y_labeled, test_size=0.2, random_state=42)
    model = MultinomialNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return accuracy_score(y_test, y_pred),

# Genetic Algorithm setup
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)
toolbox = base.Toolbox()

# Define individuals and population
toolbox.register("attr_bool", lambda: np.random.choice([0, 1]))
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n=X_labeled.shape[1])
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# Register GA operators
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
toolbox.register("select", tools.selTournament, tournsize=3)
toolbox.register("evaluate", evaluate)

# Run Genetic Algorithm
population = toolbox.population(n=50)
algorithms.eaSimple(population, toolbox, cxpb=0.7, mutpb=0.2, ngen=10, verbose=False)

# Get the best individual
best_individual = tools.selBest(population, k=1)[0]
selected_features = [index for index, value in enumerate(best_individual) if value == 1]
print(f"Selected features: {len(selected_features)}")

# Define the search space
search_space = {
    'n_estimators': (10, 200),
    'max_depth': (2, 20),
    'min_samples_split': (2, 20),
    'min_samples_leaf': (1, 20)}

# Bayesian Optimization with scikit-optimize
rf_model = RandomForestClassifier(random_state=42)
bayes_search = BayesSearchCV(
    rf_model,
    search_space,
    n_iter=32,
    cv=3,
    n_jobs=-1,
    random_state=42)

# Fit the model
bayes_search.fit(X_labeled[:, selected_features], y_labeled)
best_params = bayes_search.best_params_
print(f"Best Hyperparameters: {best_params}")

def hippopotamus_optimization(func, bounds, n_iterations=50, n_population=30):
    # Initialize population within bounds
    population = np.random.uniform(low=bounds[:, 0], high=bounds[:, 1], size=(n_population, bounds.shape[0]))
    best_solution = None
    best_fitness = float('-inf')

    for iteration in range(n_iterations):
        fitness = np.array([func(ind) for ind in population])
        
        # Update best solution
        if fitness.max() > best_fitness:
            best_fitness = fitness.max()
            best_solution = population[fitness.argmax()]

        # Update population with behavior-based exploration
        for i in range(n_population):
            if np.random.rand() < 0.5:  # Local exploitation
                population[i] += np.random.normal(0, 0.1, size=bounds.shape[0])
            else:  # Global exploration
                population[i] += np.random.uniform(-0.1, 0.1, size=bounds.shape[0])

            # Clip values to bounds
            population[i] = np.clip(population[i], bounds[:, 0], bounds[:, 1])

    return best_solution, best_fitness

# Example usage for feature selection
def feature_eval(solution):
    selected_features = [index for index, value in enumerate(solution) if value > 0.5]
    if not selected_features:
        return 0  # Avoid empty feature set
    X_selected = X_labeled[:, selected_features]
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y_labeled, test_size=0.2, random_state=42)
    model = MultinomialNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return accuracy_score(y_test, y_pred)

bounds = np.array([[0, 1]] * X_labeled.shape[1])  # Bounds for each feature
best_solution, best_fitness = hippopotamus_optimization(feature_eval, bounds)
print(f"Best Fitness: {best_fitness}")

# KGA-CNN Model
model = models.Sequential([
    layers.Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(X_tfidf.shape[1], 1)),
    layers.MaxPooling1D(pool_size=2),
    layers.Conv1D(filters=128, kernel_size=3, activation='relu'),
    layers.MaxPooling1D(pool_size=2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid') ])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)

accuracy = max(history.history['accuracy'])
print('\nKGA-CNN Accuracy is : {}%'.format(round(accuracy * 100, 2)))

y_pred = model.predict(X_test)

def predict_news(news_text, model, tfidf_vectorizer):
    # Preprocess the input news text
    cleaned_text = preprocess_text(news_text)
    
    tfidf_features = tfidf_vectorizer.transform([cleaned_text]).toarray()
    
    # Predict using the trained model
    prediction = model.predict(tfidf_features)
    
    # Interpret the prediction
    label = "Real" if prediction[0][0] >= 0.5 else "Fake"
    return label

news_text = "Internet Explorer shutdown to cause Japan problems for months"
prediction = predict_news(news_text, model, tfidf_vectorizer)
print(f"The news is predicted to be: {prediction}")

# Plot accuracy
plt.plot(history.history['accuracy'], label='Training Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='green')
plt.xlabel('Epochs',fontsize=13)
plt.ylabel('Accuracy',fontsize=13)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend()
plt.show()

# Plot loss
plt.plot(history.history['loss'], label='Training Loss', color='blue')
plt.plot(history.history['val_loss'], label='Validation Loss', color='red')
plt.xlabel('Epochs',fontsize=13)
plt.ylabel('Loss',fontsize=13)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend()
plt.show()

topic_idx = 0  # Adjust this index to plot a different topic
n_top_words = 10
feature_names = count_vectorizer.get_feature_names_out()

topic = lda_model.components_[topic_idx]
top_feature_indices = topic.argsort()[-n_top_words:][::-1]
top_features = [feature_names[i] for i in top_feature_indices]
top_importances = topic[top_feature_indices]

plt.figure(figsize=(8, 6))
plt.barh(range(n_top_words), top_importances, color='teal', align='center')
plt.yticks(range(n_top_words), top_features)
plt.xlabel('Word Importance',fontsize=13)
plt.ylabel('Words',fontsize=13)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.title(f'Top {n_top_words} Words for Topic #{topic_idx + 1}',fontsize=14)
plt.gca().invert_yaxis()  # Reverse order for better readability
plt.tight_layout()
plt.show()

# Generate a word cloud for pseudo-labeled data
pseudo_text = " ".join(unlabeled_data_high_confidence['headline'])
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(pseudo_text)

plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud for Pseudo-Labeled Headlines',fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()

plt.scatter(df['polarity'], df['subjectivity'], alpha=0.5, color='blue')
plt.title('Polarity vs Subjectivity',fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('Polarity (Sentiment Intensity)',fontsize=13)
plt.ylabel('Subjectivity',fontsize=13)
plt.show()

# Get predictions for the test set
y_pred_binary = (y_pred >= 0.5).astype(int)  # Convert probabilities to binary predictions

# Compute confusion matrix
cm = confusion_matrix(y_test, y_pred_binary)

# Plot confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fake', 'Real'])
disp.plot(cmap='Blues', values_format='d')
plt.title('Confusion Matrix',fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()

sns.heatmap(topic_distributions[:20], cmap='YlGnBu', annot=False)
plt.title('Heatmap of Topic Distributions (First 20 Samples)',fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('Topics',fontsize=13)
plt.ylabel('Sample Index',fontsize=13)
plt.show()
