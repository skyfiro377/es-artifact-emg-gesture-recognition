import numpy as np

def lu_decomposition(A):
    """
    LU分解函数
    :param A: 输入矩阵
    :return: L(单位下三角矩阵), U(上三角矩阵), P(置换矩阵)
    """
    n = A.shape[0]
    L = np.eye(n)  # 单位下三角矩阵
    U = A.copy()   # 上三角矩阵
    P = np.eye(n)  # 置换矩阵
    
    for k in range(n-1):
        # 部分主元选择
        pivot = np.argmax(np.abs(U[k:, k])) + k
        if pivot != k:
            # 交换行
            U[[k, pivot], :] = U[[pivot, k], :]
            P[[k, pivot], :] = P[[pivot, k], :]
            if k > 0:
                L[[k, pivot], :k] = L[[pivot, k], :k]
        
        # LU分解
        for j in range(k+1, n):
            L[j, k] = U[j, k] / U[k, k]
            U[j, k:] = U[j, k:] - L[j, k] * U[k, k:]
    
    return L, U, P

def lu_inverse(A):
    """
    使用LU分解求矩阵的逆
    :param A: 输入矩阵
    :return: A的逆矩阵
    """
    n = A.shape[0]
    # 执行LU分解
    L, U, P = lu_decomposition(A)
    
    # 初始化逆矩阵
    inv_A = np.zeros((n, n))
    
    # 解方程组 A*inv_A = I
    I = np.eye(n)
    
    for i in range(n):
        # 前向替换解 Ly = Pb
        y = np.zeros(n)
        Pb = np.dot(P, I[:, i])
        
        for j in range(n):
            y[j] = Pb[j] - np.dot(L[j, :j], y[:j])
        
        # 后向替换解 Ux = y
        x = np.zeros(n)
        for j in range(n-1, -1, -1):
            x[j] = (y[j] - np.dot(U[j, j+1:], x[j+1:])) / U[j, j]
        
        inv_A[:, i] = x
    
    return inv_A

# 示例使用
if __name__ == "__main__":
    # 测试矩阵
    A = np.array([[4, 3, 2],
                  [1, 1, 1],
                  [0, 1, 0]], dtype=float)
    
    print("原矩阵A:")
    print(A)
    
    inv_A = lu_inverse(A)
    print("\n逆矩阵A⁻¹:")
    print(inv_A)
    
    # 验证结果
    print("\n验证 A × A⁻¹ = I:")
    print(np.dot(A, inv_A))
