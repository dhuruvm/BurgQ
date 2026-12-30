namespace BurgQ.Operations {
    import Std.Intrinsic.*;
    import Std.Math.*;

    /// Apply two-qubit Ising XX rotation: exp(-i * theta / 2 * (X \otimes X)).
    operation ApplyRXX(theta : Double, q0 : Qubit, q1 : Qubit) : Unit is Adj + Ctl {
        H(q0);
        H(q1);
        CNOT(q0, q1);
        Rz(theta, q1);
        CNOT(q0, q1);
        H(q0);
        H(q1);
    }

    /// Apply two-qubit Ising YY rotation: exp(-i * theta / 2 * (Y \otimes Y)).
    operation ApplyRYY(theta : Double, q0 : Qubit, q1 : Qubit) : Unit is Adj + Ctl {
        Adjoint S(q0);
        H(q0);
        Adjoint S(q1);
        H(q1);
        CNOT(q0, q1);
        Rz(theta, q1);
        CNOT(q0, q1);
        H(q0);
        S(q0);
        H(q1);
        S(q1);
    }

    /// Apply two-qubit Ising ZZ rotation: exp(-i * theta / 2 * (Z \otimes Z)).
    operation ApplyRZZ(theta : Double, q0 : Qubit, q1 : Qubit) : Unit is Adj + Ctl {
        CNOT(q0, q1);
        Rz(theta, q1);
        CNOT(q0, q1);
    }

    /// Apply controlled Rx(theta) gate with |1> control.
    operation ApplyCRX(theta : Double, control : Qubit, target : Qubit) : Unit is Adj + Ctl {
        H(target);
        ApplyCRZ(theta, control, target);
        H(target);
    }

    /// Apply controlled Ry(theta) gate with |1> control.
    operation ApplyCRY(theta : Double, control : Qubit, target : Qubit) : Unit is Adj + Ctl {
        Ry(theta / 2.0, target);
        CNOT(control, target);
        Ry(-theta / 2.0, target);
        CNOT(control, target);
    }

    /// Apply controlled Rz(theta) gate with |1> control.
    operation ApplyCRZ(theta : Double, control : Qubit, target : Qubit) : Unit is Adj + Ctl {
        Rz(theta / 2.0, target);
        CNOT(control, target);
        Rz(-theta / 2.0, target);
        CNOT(control, target);
    }

    /// Angle-encode a classical feature vector via Rx rotations.
    operation EncodeAngleRx(features : Double[], qs : Qubit[]) : Unit is Adj + Ctl {
        let n = Length(qs);
        for i in 0..n - 1 {
            if i < Length(features) {
                Rx(features[i], qs[i]);
            }
        }
    }

    /// Angle-encode a classical feature vector via Ry rotations.
    operation EncodeAngleRy(features : Double[], qs : Qubit[]) : Unit is Adj + Ctl {
        let n = Length(qs);
        for i in 0..n - 1 {
            if i < Length(features) {
                Ry(features[i], qs[i]);
            }
        }
    }

    /// Angle-encode a classical feature vector via Rz rotations.
    operation EncodeAngleRz(features : Double[], qs : Qubit[]) : Unit is Adj + Ctl {
        let n = Length(qs);
        for i in 0..n - 1 {
            if i < Length(features) {
                Rz(features[i], qs[i]);
            }
        }
    }

    /// IQP-style feature encoding using Hadamards, Rz rotations, and nearest-neighbor RZZ couplings.
    operation EncodeIQP(features : Double[], qs : Qubit[]) : Unit is Adj + Ctl {
        let n = Length(qs);
        for i in 0..n - 1 {
            H(qs[i]);
            if i < Length(features) {
                Rz(features[i], qs[i]);
            }
        }
        for i in 0..n - 2 {
            if i < Length(features) {
                ApplyRZZ(features[i], qs[i], qs[i + 1]);
            }
        }
    }

    /// Linear CNOT entangling ladder.
    operation EntangleLinearCNOT(qs : Qubit[]) : Unit is Adj + Ctl {
        let n = Length(qs);
        for i in 0..n - 2 {
            CNOT(qs[i], qs[i + 1]);
        }
    }

    /// Ring/circular CNOT entangling layer.
    operation EntangleRingCNOT(qs : Qubit[]) : Unit is Adj + Ctl {
        let n = Length(qs);
        if n > 1 {
            for i in 0..n - 1 {
                CNOT(qs[i], qs[(i + 1) % n]);
            }
        }
    }

    /// All-to-all CZ entangling layer.
    operation EntangleFullCZ(qs : Qubit[]) : Unit is Adj + Ctl {
        let n = Length(qs);
        for i in 0..n - 1 {
            for j in i + 1..n - 1 {
                CZ(qs[i], qs[j]);
            }
        }
    }

    /// Apply a single gate instruction encoded by the BURG Q Rust compiler opcode table.
    /// Opcodes: H=1, X=2, Y=3, Z=4, S=5, Sdg=6, T=7, Tdg=8,
    ///          Rx=10, Ry=11, Rz=12, CNOT=20, CZ=21, SWAP=22,
    ///          Rxx=30, Ryy=31, Rzz=32, CRx=40, CRy=41, CRz=42.
    operation ApplyGateCode(code : Int, q0 : Int, q1 : Int, angle : Double, qs : Qubit[]) : Unit is Adj {
        if code == 1 {
            H(qs[q0]);
        } elif code == 2 {
            X(qs[q0]);
        } elif code == 3 {
            Y(qs[q0]);
        } elif code == 4 {
            Z(qs[q0]);
        } elif code == 5 {
            S(qs[q0]);
        } elif code == 6 {
            Adjoint S(qs[q0]);
        } elif code == 7 {
            T(qs[q0]);
        } elif code == 8 {
            Adjoint T(qs[q0]);
        } elif code == 10 {
            Rx(angle, qs[q0]);
        } elif code == 11 {
            Ry(angle, qs[q0]);
        } elif code == 12 {
            Rz(angle, qs[q0]);
        } elif code == 20 {
            CNOT(qs[q0], qs[q1]);
        } elif code == 21 {
            CZ(qs[q0], qs[q1]);
        } elif code == 22 {
            SWAP(qs[q0], qs[q1]);
        } elif code == 30 {
            ApplyRXX(angle, qs[q0], qs[q1]);
        } elif code == 31 {
            ApplyRYY(angle, qs[q0], qs[q1]);
        } elif code == 32 {
            ApplyRZZ(angle, qs[q0], qs[q1]);
        } elif code == 40 {
            ApplyCRX(angle, qs[q0], qs[q1]);
        } elif code == 41 {
            ApplyCRY(angle, qs[q0], qs[q1]);
        } elif code == 42 {
            ApplyCRZ(angle, qs[q0], qs[q1]);
        } else {
            fail $"Unsupported BURG Q gate opcode: {code}";
        }
    }
}
