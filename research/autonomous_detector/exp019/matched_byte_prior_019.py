"""Matched descriptive byte priors; pure stdlib, no data/health authority.

Categorical total Dirichlet strength is exactly ONE: alpha_y=1/256.
Its eight marginals equal Jeffreys(1/2,1/2) on the SAME complete-byte rows.
Caller must authenticate identical original007 source identities and supplied
eight model count rows. This module checks count algebra, not row membership.
No fitting selection, threshold, mixture, alarm, provenance or detector claim.
"""
from dataclasses import dataclass
from fractions import Fraction
import math

MAX_N=(1<<53)-1


def need(ok,message):
    if not ok:raise ValueError(message)


def integer(value,maximum,message):
    need(type(value) is int and 0<=value<=maximum,message)


def logratio(numerator,denominator):
    # Near1 use the exact integer complement before F64 division/log1p;
    # subtracting two large logcounts could erase a genuinely nonzero loss.
    need(0<numerator<denominator,'Strictly proper positive probability ratio')
    if 2*numerator>=denominator:
        return math.log1p(-(denominator-numerator)/denominator)
    return math.log(numerator)-math.log(denominator)


@dataclass(frozen=True)
class BytePrior:
    counts:tuple
    original_bit_counts:tuple

    def __post_init__(self):
        need(type(self.counts) is tuple and len(self.counts)==256,'Immutable ALL256 native code counts')
        for value in self.counts:integer(value,MAX_N,'Exact bounded nonnegative code counts, no bool/float')
        total=sum(self.counts)
        need(0<total<=MAX_N,'Nonempty bounded complete-byte fitting population')
        rows=self.original_bit_counts
        need(type(rows) is tuple and len(rows)==8,'Original007 exact eight physical bit count rows')
        for bit,pair in enumerate(rows):
            need(type(pair) is tuple and len(pair)==2,'Immutable(zeros,ones) row in physical LSB0 order')
            for value in pair:integer(value,MAX_N,'Original007 exact bounded state count')
            need(sum(pair)==total,'ALL8original bit denominators equal exact same complete-byte N')
            ones=sum(n for code,n in enumerate(self.counts) if (code>>bit)&1)
            need(pair==(total-ones,ones),'Exact supplied original007 bit counts equal byte histogram marginals')

    @property
    def n(self):return sum(self.counts)

    def categorical(self,y):
        integer(y,255,'Native byte code0..255')
        return Fraction(256*self.counts[y]+1,256*(self.n+1))

    def bit_one(self,bit):
        integer(bit,7,'Physical LSB0 bit0..7')
        return Fraction(2*self.original_bit_counts[bit][1]+1,2*(self.n+1))

    def factorized(self,y):
        integer(y,255,'Native byte code0..255')
        result=Fraction(1)
        for bit in range(8):
            p=self.bit_one(bit);result*=p if (y>>bit)&1 else 1-p
        return result

    def logmass(self,y):
        """Two finite stable count-log masses; no probability underflow/clamp.

        F64 logarithms are descriptive approximations; exact probabilities are
        available separately. This method does not certify strict gain signs.
        """
        integer(y,255,'Native byte code0..255')
        n=self.n
        cat=logratio(256*self.counts[y]+1,256*(n+1))
        atoms=[]
        for bit,pair in enumerate(self.original_bit_counts):
            count=pair[(y>>bit)&1]
            atoms.append(logratio(2*count+1,2*(n+1)))
        product=math.fsum(atoms)
        need(math.isfinite(cat) and math.isfinite(product),'Finite positive-probability log masses')
        return dict(categorical=cat,factorized=product)

    def nll(self,y):
        return {name:-value for name,value in self.logmass(y).items()}

    def verify_mass(self):
        """Exact all-code mass and marginal identities, never a source audit."""
        cat=tuple(self.categorical(y) for y in range(256))
        product=tuple(self.factorized(y) for y in range(256))
        need(sum(cat,Fraction())==sum(product,Fraction())==1,'Both proper all256-code PMFs')
        for bit in range(8):
            marginal=sum((p for y,p in enumerate(cat) if (y>>bit)&1),Fraction())
            need(marginal==self.bit_one(bit),'Categorical marginal exactly original007 Jeffreys marginal')
            need(sum((p for y,p in enumerate(product) if (y>>bit)&1),Fraction())==marginal,'Matched factorized marginal identity')
        return dict(codes=256,bits=8,n=self.n,exact_mass_and_marginals_verified=True,
            source_membership_verified=False,healthy_classification=False,threshold_selected=False)
