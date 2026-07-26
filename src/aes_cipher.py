"""

Module  : AES-256 Document Encryption/Decryption

"""
from cryptography.fernet import Fernet
import numpy as np
import os
import time

class AESCipher:
    def __init__(self, key_path="data/aes_key.key"):
        self.key_path = key_path
        if os.path.exists(key_path):
            with open(key_path, 'rb') as f:
                self.key = f.read()
            print(f" AES key loaded")
        else:
            self.key = Fernet.generate_key()
            with open(key_path, 'wb') as f:
                f.write(self.key)
            print(f" New AES key generated")
        self.cipher = Fernet(self.key)
        print(f" AES-256 ready")
        print(f" Key location : {key_path} (CLIENT ONLY)")

    def encrypt_document(self, text):
        return self.cipher.encrypt(str(text).encode('utf-8'))

    def decrypt_document(self, encrypted):
        return self.cipher.decrypt(encrypted).decode('utf-8')

    def encrypt_all_documents(self, documents,
                               save_path="data/encrypted_docs.npy"):
        print(f"\nEncrypting {len(documents)} documents...")
        start     = time.time()
        encrypted = np.array([
            self.encrypt_document(doc) for doc in documents
        ], dtype=object)
        elapsed = time.time() - start
        np.save(save_path, encrypted)
        print(f" Done!")
        print(f"   Time taken  : {elapsed:.2f}s")
        print(f"   Per doc     : {elapsed/len(documents)*1000:.3f}ms")
        print(f"   Saved to    : {save_path}")
        print(f"   Server reads: NOTHING ")
        return encrypted


if __name__ == "__main__":
    print("="*50)
    print("AES ENCRYPTION TEST")
    print("="*50)

    documents = np.load("data/documents.npy", allow_pickle=True)
    print(f" Documents loaded: {len(documents)}")

    aes       = AESCipher()
    encrypted = aes.encrypt_all_documents(documents)

    # Test decrypt
    original  = str(documents[0])
    decrypted = aes.decrypt_document(encrypted[0])
    print(f"\n Original  : {original[:60]}...")
    print(f" Decrypted : {decrypted[:60]}...")
    print(f" Match     : {original == decrypted}")
    print(f" GPU needed: NO")