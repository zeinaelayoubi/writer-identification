import numpy as np
from scipy import linalg
from sklearn.utils import check_array
from sklearn.utils import as_float_array
from sklearn.utils.extmath import fast_logdet, randomized_svd
from sklearn.base import TransformerMixin, BaseEstimator

def array2d(x):
    """Ensure X is at least 2d"""
    return check_array(x, ensure_2d=True)

class RegularizedPCA(BaseEstimator, TransformerMixin):
    """Regularized Principal Component Analysis (PCA)

    Linear dimensionality reduction using Singular Value Decomposition of the
    data with optional regularization and whitening.
    """

    def __init__(self, n_components=None, copy=True, whiten=False,
                 regularization=10**-5, start_component=0):
        self.n_components = n_components
        self.copy = copy
        self.whiten = whiten
        self.regularization = regularization
        self.start_c = start_component

    def fit(self, X):
        """Fit the model with X.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.

        Returns
        -------
        self : object
            Returns self.
        """
        X = array2d(X)
        n_samples, n_features = X.shape
        X = as_float_array(X, copy=self.copy)

        # Center data
        self.mean_ = np.mean(X, axis=0)
        X -= self.mean_

        # Compute SVD
        U, S, V = linalg.svd(X, full_matrices=False)
        explained_variance_ = (S ** 2) / n_samples
        explained_variance_ratio_ = (explained_variance_ /
                                   explained_variance_.sum())
        components_ = V

        # Handle n_components
        n_components = self.n_components
        if n_components is None:
            n_components = n_features

        # Store components and variances
        self.n_samples_ = n_samples
        self.components_ = components_[self.start_c:self.start_c+n_components]
        self.explained_variance_ = explained_variance_[self.start_c:self.start_c+n_components]
        self.explained_variance_ratio_ = explained_variance_ratio_[self.start_c:self.start_c+n_components]
        self.n_components_ = n_components
        return self

    def transform(self, X):
        """Apply dimensionality reduction to X.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            New data, where n_samples is the number of samples
            and n_features is the number of features.

        Returns
        -------
        X_new : array-like, shape (n_samples, n_components)
            Transformed array.
        """
        X = array2d(X)
        if self.mean_ is not None:
            X -= self.mean_

        X_transformed = np.dot(X, self.components_.T)
        if self.whiten:
            X_transformed /= np.sqrt(self.explained_variance_ +
                                   self.regularization)
        return X_transformed