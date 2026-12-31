use super::state::{clear_nearest, faded};

#[test]
fn only_unambiguous_minima_skip_numpy() {
    assert_eq!(clear_nearest(&[3.0, 1.0, 2.0], &[0.0]), Some(1));
    assert_eq!(clear_nearest(&[-1.0, 1.0], &[0.0]), None);
    assert_eq!(clear_nearest(&[1.0, 1.0 + f64::EPSILON], &[0.0]), None);
    assert_eq!(clear_nearest(&[0.0, 1e-160], &[0.0]), None);
    assert_eq!(clear_nearest(&[0.0, f64::MAX], &[0.0]), None);
}

#[test]
fn allow_resolvable_gaps_but_defer_rounded_ties() {
    let mut centres = [0.0; 128];
    centres[0] = 1.0;
    centres[64] = 1.0 + 128.0 * f64::EPSILON;
    assert_eq!(clear_nearest(&centres, &[0.0; 64]), Some(0));
    centres[64] = 1.0;
    centres[65] = f64::EPSILON.sqrt();
    assert_eq!(clear_nearest(&centres, &[0.0; 64]), None);
    assert_eq!(clear_nearest(&[1e-155, 2e-155], &[0.0]), None);
    // A gap of 20 EPSILON is less than 64 summed squares can be off by, so numpy might order these two the other way.
    centres[64] = 1.0 + 10.0 * f64::EPSILON;
    centres[65] = 0.0;
    assert_eq!(clear_nearest(&centres, &[0.0; 64]), None);
}

#[test]
fn prune_only_below_cutoff() {
    assert!(!faded(1.0, 5.0, -0.2, -0.2));
    assert!(faded(1.0, 5.0, -0.3, -0.2));
    assert!(!faded(5.0, 5.0, -0.7, -0.1));
    assert!(faded(0.4, 0.5, 0.0, 0.0));
}
