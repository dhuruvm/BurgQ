namespace BurgQ.Measurements {
    import Std.Intrinsic.*;
    import Std.Measurement.*;

    /// Rotate qubit into computational Z basis for measuring the given Pauli code:
    /// I=0, X=1, Y=2, Z=3.
    operation ApplyPauliBasisRotation(pauliCode : Int, q : Qubit) : Unit is Adj + Ctl {
        if pauliCode == 1 {
            H(q);
        } elif pauliCode == 2 {
            Adjoint S(q);
            H(q);
        }
    }

    /// Measure every qubit in the specified Pauli basis, resetting all qubits cleanly.
    operation MeasureInPauliBasis(pauliCodes : Int[], qs : Qubit[]) : Result[] {
        let n = Length(qs);
        mutable results = [];
        for i in 0..n - 1 {
            let p = if i < Length(pauliCodes) { pauliCodes[i] } else { 3 };
            ApplyPauliBasisRotation(p, qs[i]);
            set results += [MResetZ(qs[i])];
        }
        return results;
    }

    /// Convert Result to eigenvalue (+1.0 for Zero, -1.0 for One).
    function ResultToSign(r : Result) : Double {
        if r == Zero { 1.0 } else { -1.0 }
    }

    /// Compute parity eigenvalue (+1.0 or -1.0) over the specified qubit subset.
    function SubsetParity(results : Result[], qubits : Int[]) : Double {
        mutable parity = 1.0;
        let n = Length(results);
        for q in qubits {
            if q < 0 or q >= n {
                fail $"SubsetParity qubit index {q} out of bounds for {n} results";
            }
            if results[q] == One {
                set parity = -parity;
            }
        }
        return parity;
    }
}
