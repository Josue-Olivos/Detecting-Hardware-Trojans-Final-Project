import time
from preprocess import prepare_data
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score, classification_report
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA


def pca_naive_bayes():

    """
    This function performs classification with PCA with Gaussian Naive Bayes.
    """

    train_x, test_x, train_y, test_y = prepare_data()
    train_x = np.asarray(train_x, dtype=float)
    test_x = np.asarray(test_x, dtype=float)
    train_y = np.asarray(train_y).ravel()
    test_y = np.asarray(test_y).ravel()
 
    start = time.time()
 
    # Keep enough principal components to explain 95% of the variance.
    pca = PCA(n_components=0.95, svd_solver="full")
    train_pca = pca.fit_transform(train_x)
    test_pca = pca.transform(test_x)
 
    # Calculate each class's prior probability, mean, and variance.

    classes = np.unique(train_y)
    priors = []
    means = []
    variances = []
    variance_floor = 1e-9 * max(

        float(np.var(train_pca, axis=0).max()),

        1.0

    )
 
    for class_label in classes:
        class_samples = train_pca[train_y == class_label]
        priors.append(len(class_samples) / len(train_y))
        means.append(np.mean(class_samples, axis=0))
        variances.append(np.var(class_samples, axis=0) + variance_floor)
 
    # Calculate the log probability of each test sample belonging
    # to each class, then choose the class with the highest score.
    log_probabilities = np.zeros((len(test_pca), len(classes)))
 
    for i in range(len(classes)):
        log_prior = np.log(priors[i])
        log_likelihood = -0.5 * np.sum(np.log(2.0 * np.pi * variances[i]) + ((test_pca - means[i]) ** 2) / variances[i], axis=1)
        log_probabilities[:, i] = log_prior + log_likelihood
 
    predictions = classes[np.argmax(log_probabilities, axis=1)]
    end = time.time()
    time_ = end - start
 
    accuracy = 100 * accuracy_score(test_y, predictions)
 
    overall_accuracy = accuracy_score(test_y, predictions)
    balanced_accuracy = balanced_accuracy_score(test_y, predictions)
    
    print("PCA with Gaussian Naive Bayes Results\n")
    print("Training lasted %.4f seconds" % time_)
    print("Overall Accuracy = %.4f%%" % (overall_accuracy * 100))
    print("Balanced Accuracy = %.4f%%" % (balanced_accuracy * 100))
    print()
    print(classification_report(
        test_y,
        predictions,
        labels=[0, 1],
        target_names=["Trojan Free", "Trojan Infected"],
        digits=4,
        zero_division=0
    ))
 
    return time_, accuracy

def lightgbm():
    """
    This function performs classification with LightGBM.
    """
    train_x, test_x, train_y, test_y = prepare_data()
    train_y = train_y.reshape((train_y.shape[0], ))
    test_y = test_y.reshape((test_y.shape[0], ))


    clf = LGBMClassifier(
        n_estimators=50,
        learning_rate=0.1,
        class_weight='balanced',
        random_state=42,
        verbose=-1
    )

    start = time.time()
    clf.fit(train_x, train_y)
    end = time.time()

    # Get probability of class 1 (Trojan Infected)
    y_prob = clf.predict_proba(test_x)[:, 1]
    
    # Lowering the threshold for class 1 makes the model stricter
    y_pred = (y_prob >= 0.30).astype(int)


    time_ = end - start
    accuracy = 100 * accuracy_score(test_y, y_pred)
    bal_accuracy = 100 * balanced_accuracy_score(test_y, y_pred)

    print("LightGBM results\n")
    print("Training lasted %.4f seconds" % time_)
    print("Overall Accuracy = %.4f%%" % accuracy)
    print("Balanced Accuracy = %.4f%%\n" % bal_accuracy)
    print(classification_report(test_y, y_pred, target_names=['Trojan Free', 'Trojan Infected'], digits=4))

    return (time_, accuracy)


pca_naive_bayes()
lightgbm()


